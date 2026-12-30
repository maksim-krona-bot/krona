#include <krona/solvers/scalar/solver.hpp>
#include <krona/boundary/physical/manager.hpp>
#include <krona/boundary/physical/models.hpp>
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>
#include <krona/transport/turbulence/models/spalart_allmaras/negative.hpp>
#include <krona/linalg/runtime.hpp>
#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <solvers/incompressible/mesh_helpers.hpp>

#include <array>
#include <cmath>
#include <limits>

namespace nonlinear_scalar_tests {

using namespace krona;
using test::Exec;
using test::check;
using R = ComputeReal;
using Solver = solvers::scalar::Solver<>;
using Scheme = transport::scalar::TimeScheme;
using Mass = transport::transient::UniformMass<R>;
using Sample = transport::balance::LinearizedSource<R>;
using SA = transport::turbulence::SpalartAllmarasNegative<R>;
namespace bc = boundary::scalar;

/// @brief Flow along the x axis. The normal changes sign on the other side of an MPI face.
struct Flux {
    R speed = 0; ///< Velocity in the x direction at unit density.

    /// @brief Integrates the mass flux over one face.
    /// @tparam Context Interior or boundary face geometry.
    /// @param c Face normal and area.
    /// @return Signed mass flow rate.
    template<class Context>
    KOKKOS_INLINE_FUNCTION R operator()(const Context& c) const { return speed * c.nx * c.area; }
};

constexpr Flux flux{};
constexpr auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<R>{1}};

/// @brief A closed box with twelve cells, each of volume 1/2.
struct Box {
    mpi::CommView comm = mpi::CommView::world(); ///< Partitions along x share the same box.
    test_incompressible::MeshFixture mesh =
        test_incompressible::make_quad_box_mesh(6, 2, 6, 1, 1, 0, 0, comm.rank(), comm.size()); ///< Host geometry.
    test_incompressible::DeviceFixture<Exec, R> device; ///< Device mesh and boundary layout.
    bc::Manager<Exec, R> boundary;                     ///< Zero normal gradient, except at prescribed ends.
    fields::FieldStorage<StorageReal> q;               ///< Trial field.
    fields::FieldStorage<StorageReal, 3> grad;         ///< Trial gradient.

    /// @brief Fills the unknown before the first iteration.
    /// @param exec Execution instance used by the solver.
    /// @param initial Initial scalar value.
    /// @param profile Prescribe q = 1 + x at both ends of the box.
    Box(const Exec& exec, StorageReal initial, bool profile = false)
        : device(mesh, exec), boundary(device.layout),
          q("q", device.layout.required_field_size(), fields::FieldLocation::CellExtnd, exec),
          grad("grad_q", q.size(), fields::FieldLocation::CellExtnd, exec) {
        for (LocalIndex patch = 0; patch < 6; ++patch) {
            if (profile && patch < 2) boundary.set(patch, bc::FixedValue<R>{patch == 0 ? R{1} : R{7}});
            else boundary.set(patch, bc::NormalGradient<R>{0});
        }
        boundary.finalize();
        q.fill_async(exec, initial);
    }

    /// @brief Uses the same solver setup for steady and transient checks.
    /// @param exec Execution instance used by the fields.
    /// @param scheme Time scheme to exercise.
    /// @param relaxation Fraction of the increment to apply.
    /// @param deferred Enables linear reconstruction and the nonorthogonal correction.
    /// @return A scalar solver borrowing the box fields.
    Solver solver(const Exec& exec, Scheme scheme, R relaxation = 1, bool deferred = false) {
        solvers::scalar::Options options;
        options.time_scheme = scheme;
        options.time_step = 1;
        options.outer.relaxation = relaxation;
        options.linear.method = "FGMRES";
        options.linear.preconditioner = "NONE";
        options.nonorthogonal_correction = deferred;
        if (deferred) options.reconstruction.method = transport::scalar::ReconstructionMethod::Linear;
        return Solver(mesh.host, device.mesh.view(), device.connectivity.view(), device.geometry.view(),
                      mesh.halo_plan(), q.view(), grad.view(), options, comm, exec);
    }

    /// @brief Tests all slots, including MPI ghosts and boundary values.
    /// @param exec Execution instance that last updated the fields.
    /// @param expected Exact spatially uniform answer.
    void verify(const Exec& exec, R expected) {
        const auto h = test::host_snapshot(exec, q.view().component(0));
        const R tol = R{128} * Kokkos::epsilon_v<StorageReal>;
        for (std::size_t i = 0; i < q.size(); ++i)
            test::near(static_cast<R>(h(i)), expected, tol, "updated scalar");
        for (int j = 0; j < 3; ++j) {
            const auto g = test::host_snapshot(exec, grad.view().component(j));
            for (std::size_t i = 0; i < q.size(); ++i)
                test::near(static_cast<R>(g(i)), R{0}, tol, "gradient of a constant");
        }
    }
};

/// @brief A nonlinear source with a known positive root at q = 2.
struct Reaction {
    Solver::Field field; ///< Current trial value.

    /// @brief Evaluates 4 - q^2 at one cell.
    /// @param i Owned cell index.
    /// @return Source and its exact slope.
    KOKKOS_INLINE_FUNCTION Sample operator()(std::size_t i) const {
        const R q = field(i);
        return {4 - q*q, -2*q};
    }
};

/// @brief Checks the Newton step, volume, residual, relaxation and repeated assembly.
/// @param exec Execution instance for this case.
void steady(const Exec& exec) {
    Box box(exec, 1);
    auto solver = box.solver(exec, Scheme::Steady, R{0.5});
    const Reaction reaction{box.q.view()};
    const auto first = solver.iterate_steady(box.boundary, flux, law, reaction);
    const auto norm = std::sqrt(12.) * 1.5;
    test::near(static_cast<double>(first.residual), norm, 128.*Kokkos::epsilon_v<SolverReal>, "global residual");
    box.verify(exec, R{1.75});
    const auto second = solver.iterate_steady(box.boundary, flux, law, reaction);
    check(second.residual < first.residual, "residual falls after one nonlinear step");
    box.verify(exec, R{1.75} + R{0.5} * (4 - R{1.75}*R{1.75}) / R{3.5});
}

/// @brief Caps the relaxed candidate at a prescribed upper bound.
struct Limit {
    /// @brief Checks that the constraint receives the relaxed value.
    /// @param candidate Value after relaxation.
    /// @return Value no larger than 1.5.
    KOKKOS_INLINE_FUNCTION R operator()(std::size_t, R, R candidate) const {
        return Kokkos::min(candidate, R{1.5});
    }
};

/// @brief Verifies that the caller can limit one equation independently.
/// @param exec Execution instance for this case.
void constrained(const Exec& exec) {
    Box box(exec, 1);
    auto solver = box.solver(exec, Scheme::Steady, R{0.5});
    (void)solver.iterate_steady(box.boundary, flux, law, Reaction{box.q.view()}, Limit{});
    box.verify(exec, R{1.5});
}

/// @brief Gives every cell the same source and slope.
struct Constant {
    R rate = 2;  ///< The default adds one unit per cell after volume integration.
    R slope = 0; ///< The default leaves the diagonal unchanged.

    /// @brief Supplies both terms in an increment solve.
    /// @return Source density and slope.
    KOKKOS_INLINE_FUNCTION Sample operator()(std::size_t) const { return {rate, slope}; }
};

/// @brief Changes the trial mass without publishing any intermediate values.
/// @param exec Execution instance for this case.
void transient(const Exec& exec) {
    Box box(exec, 10);
    auto solver = box.solver(exec, Scheme::Bdf2);
    solver.initialize_history(Mass{R{0.5}}, 7);
    const auto trial = solver.iterate_transient(box.boundary, flux, law, Mass{1}, Constant{});
    check(trial.time == 8 && solver.next_time() == 8, "a trial must not advance time");
    box.verify(exec, 6);
    (void)solver.iterate_transient(box.boundary, flux, law, Mass{R{1.5}}, Constant{});
    box.verify(exec, 4);
    solver.accept_step();
    check(solver.next_time() == 9, "one accepted step");
    // Turn the source off. BDF2 gives (2*6 - 5/2)/(3/2), while backward Euler would give 6.
    const auto next = solver.iterate_transient(box.boundary, flux, law, Mass{1}, Constant{0});
    check(next.time == 9 && solver.next_time() == 9, "second trial time");
    box.verify(exec, R{19} / R{3});
    solver.accept_step();
    check(solver.next_time() == 10, "second accepted step");
}

/// @brief Combines the SA source and derivative in one call.
struct SignedSource {
    Solver::Field q;       ///< Working variable.
    Solver::Gradient grad; ///< Gradient refreshed by the solver.

    /// @brief Computes the SA terms for a cell with no mean rotation.
    /// @param i Owned cell index.
    /// @return Source and derivative per unit volume at unit density.
    KOKKOS_INLINE_FUNCTION Sample operator()(std::size_t i) const {
        const SA::State state{q(i), {grad.x(i), grad.y(i), grad.z(i)}};
        const auto terms = SA{}.source_terms({1, 1, 2, {}}, state);
        return {terms.total(), terms.derivative};
    }
};

/// @brief For a negative uniform q, a Newton step on the SA wall term halves q.
/// @param exec Execution instance for this case.
void sa_neg(const Exec& exec) {
    Box box(exec, -2);
    auto solver = box.solver(exec, Scheme::Steady);
    const SignedSource source{box.q.view(), box.grad.view()};
    (void)solver.iterate_steady(box.boundary, flux, law, source);
    box.verify(exec, -1);
    (void)solver.iterate_steady(box.boundary, flux, law, source);
    box.verify(exec, R{-0.5});
}

/// @brief Checks one SA-neg update with flow entering through the pressure outlet.
/// @param exec Execution instance for this case.
void sa_backflow(const Exec& exec) {
    namespace bp = boundary::physical;
    using Flow = bp::Incompressible<thermodynamics::ConstantDensity<R>>;
    Box box(exec, -2);
    bp::Manager<Flow, Exec, R> flow(box.device.layout, Flow{{R{1}}});
    flow.set(0, bp::PressureOutlet<R>{});
    flow.set(1, bp::PressureOutlet<R>{0, {bp::BackflowMode::DirectionTemperature, {}, {-1, 0, 0}, 0}});
    for (mesh::PatchId p = 2; p < 6; ++p) flow.set(p, bp::Symmetry{});
    flow.finalize();
    const auto view = transport::turbulence::sa::boundary_view(flow, R{-1}, R{-1});
    auto solver = box.solver(exec, Scheme::Steady);
    // At q = -1 the linearized source vanishes and both ends carry the same scalar flux.
    const auto result = solver.iterate_steady(view, Flux{-1}, law, SignedSource{box.q.view(), box.grad.view()});
    check(result.residual > 0, "the initial field is out of balance");
    box.verify(exec, -1);
}

/// @brief Reads a gradient evaluated during the current iteration.
struct GradientSource {
    Solver::Gradient grad; ///< Current cell gradients.

    /// @brief Balances advection at unit speed.
    /// @param i Owned cell index.
    /// @return Spatial derivative along the flow direction.
    KOKKOS_INLINE_FUNCTION Sample operator()(std::size_t i) const { return {grad.x(i), 0}; }
};

/// @brief A linear profile balances advection and the source, including on partition faces.
/// @param exec Execution instance for this case.
void deferred(const Exec& exec) {
    Box box(exec, 0, true);
    auto solver = box.solver(exec, Scheme::Steady, 1, true);
    auto h = box.q.create_host_buffer();
    for (std::size_t i = 0; i < h.extent(0); ++i) h(i) = 0;
    const auto n = static_cast<std::size_t>(box.mesh.host.n_own);
    for (std::size_t i = 0; i < n; ++i)
        h(i) = static_cast<StorageReal>(1 + box.mesh.host.cell_centroid_x[i]);
    Kokkos::deep_copy(exec, box.q.view().kokkos_view(), h);
    const auto result = solver.iterate_steady(box.boundary, Flux{1}, law, GradientSource{box.grad.view()});
    const auto g = test::host_snapshot(exec, box.grad.view().component(0));
    const auto values = test::host_snapshot(exec, box.q.view().component(0));
    const R tol = R{128} * Kokkos::epsilon_v<StorageReal>;
    check(result.residual < tol, "linear advection balances the gradient source");
    for (std::size_t i = 0; i < static_cast<std::size_t>(box.mesh.host.n_cells); ++i) {
        test::near(static_cast<R>(g(i)), R{1}, tol, "linear gradient");
        test::near(static_cast<R>(values(i)), R{1} + static_cast<R>(box.mesh.host.cell_centroid_x[i]),
                   tol, "linear profile remains unchanged");
    }
}

/// @brief Checks automatic acceptance on the original full-field solve path.
/// @param exec Execution instance for this case.
void legacy(const Exec& exec) {
    Box box(exec, 3);
    auto solver = box.solver(exec, Scheme::BackwardEuler);
    solver.initialize_history(Mass{1});
    const auto step = solver.advance(box.boundary, flux, law, Mass{1}, transport::balance::UniformSource<R>{2});
    check(step.time == 1 && solver.next_time() == 2, "automatic acceptance");
    box.verify(exec, 4);
}

/// @brief A second acceptance must fail before it changes history.
/// @param exec Execution instance for this case.
void reject_double_accept(const Exec& exec) {
    Box box(exec, 3);
    auto solver = box.solver(exec, Scheme::BackwardEuler);
    solver.initialize_history(Mass{1});
    (void)solver.iterate_transient(box.boundary, flux, law, Mass{1}, Constant{});
    solver.accept_step();
    solver.accept_step();
}

/// @brief A full step cannot silently overwrite a trial that still needs acceptance.
/// @param exec Execution instance for this case.
void reject_advance(const Exec& exec) {
    Box box(exec, 3);
    auto solver = box.solver(exec, Scheme::BackwardEuler);
    solver.initialize_history(Mass{1});
    (void)solver.iterate_transient(box.boundary, flux, law, Mass{1}, Constant{});
    (void)solver.advance(box.boundary, flux, law, Mass{1}, transport::balance::UniformSource<R>{2});
}

/// @brief Refuses a nonfinite slope even when the source value is finite.
/// @param exec Execution instance for this case.
void reject_slope(const Exec& exec) {
    Box box(exec, 1);
    auto solver = box.solver(exec, Scheme::Steady);
    (void)solver.iterate_steady(box.boundary, flux, law, Constant{1, std::numeric_limits<R>::quiet_NaN()});
}

/// @brief Starts the linear algebra backend for one test.
/// @tparam Run Test function.
/// @param exec Execution instance for this case.
template<void (*Run)(const Exec&)>
void run_case(const Exec& exec) {
    linalg::Runtime runtime(mpi::CommView::world());
    Run(exec);
}
} // namespace nonlinear_scalar_tests

/// @brief Runs the selected case.
/// @param argc,argv Arguments passed to the test runner.
/// @return Status from the test runner.
int main(int argc, char** argv) {
    using namespace nonlinear_scalar_tests;
    using krona::test::Case;
    const std::array cases{
        Case{"steady", run_case<steady>}, Case{"constrained", run_case<constrained>},
        Case{"transient", run_case<transient>}, Case{"sa_neg", run_case<sa_neg>},
        Case{"sa_backflow", run_case<sa_backflow>},
        Case{"deferred", run_case<deferred>}, Case{"legacy", run_case<legacy>},
        Case{"reject_double_accept", run_case<reject_double_accept>},
        Case{"reject_slope", run_case<reject_slope>}, Case{"reject_advance", run_case<reject_advance>}};
    return krona::test::run(argc, argv, "solvers.scalar.nonlinear", cases);
}
