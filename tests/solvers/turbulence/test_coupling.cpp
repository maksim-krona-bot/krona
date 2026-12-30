#include <krona/solvers/incompressible/solver.hpp>
#include <krona/solvers/turbulence/spalart_allmaras.hpp>
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>
#include <krona/linalg/runtime.hpp>

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <solvers/incompressible/mesh_helpers.hpp>

#include <array>
#include <cmath>

namespace coupling_tests {

using namespace krona;
using test::Exec;
using test::check;
using R = ComputeReal;
using S = StorageReal;
namespace si = solvers::incompressible;
namespace bp = boundary::physical;
namespace turb = transport::turbulence;
using Scheme = transport::scalar::TimeScheme;
using Model = bp::Incompressible<thermodynamics::ConstantDensity<R>>;
using SA = turb::SpalartAllmarasNegative<R>;

/// @brief Selects a full flow case or an input check.
enum class Case { Steady, Transient, Channel, Distance, Tags, Time };

/// @brief Solves the uniform negative branch of one implicit time step.
/// @param a,b Coefficients in a*q - b = dt*cw1*q^2 at unit wall distance.
/// @return Negative root.
double implicit_value(double a, double b) {
    return 2*b / (a + std::sqrt(a*a - 4*0.125*SA::Constants::cw1*b));
}

/// @brief Runs a coupled equation with the same linear systems on one or two ranks.
/// @param exec Execution instance for every field.
/// @param which Test scenario.
void run(const Exec& exec, Case which) {
    const auto comm = mpi::CommView::world();
    linalg::Runtime runtime(comm);
    const bool channel = which == Case::Channel;
    const bool transient = which == Case::Transient;
    auto box = test_incompressible::make_quad_box_mesh(6, 4, 3, 2, 1, 0, 0, comm.rank(), comm.size());
    if (which != Case::Distance) {
        auto& g = box.geometry;
        g.active_mask = g.active_mask | mesh::AuxGeomType::WallDistance;
        // The closed box uses a prescribed unit distance to isolate the nonlinear time equation.
        for (auto y : box.host.cell_centroid_y)
            g.cell_wall_dist.push_back(channel ? std::min(y, GeometryReal{2} - y) : GeometryReal{1});
    }
    test_incompressible::DeviceFixture<Exec, R> device(box, exec);
    bp::Manager<Model, Exec, R> boundary(device.layout, Model{{R{2}}});
    for (mesh::PatchId p = 0; p < 6; ++p) boundary.set(p, bp::Symmetry{});
    if (channel) {
        boundary.set(0, bp::VelocityInlet<R>{{1, 0, 0}, 0});
        boundary.set(1, bp::PressureOutlet<R>{0, {bp::BackflowMode::DirectionTemperature, {}, {-1, 0, 0}, 0}});
        boundary.set(2, bp::AdiabaticWall<R>{});
        boundary.set(3, bp::AdiabaticWall<R>{});
    }
    boundary.finalize();
    const auto n = boundary.required_field_size();
    const auto ext = fields::FieldLocation::CellExtnd;
    fields::FieldStorage<S, 3, Exec> u("U", n, ext, exec), dp("dp", n, ext, exec);
    fields::FieldStorage<S, 1, Exec> p("p", n, ext, exec);
    fields::FieldStorage<S, 9, Exec> du("du", n, ext, exec);
    fields::FieldStorage<S, 1, Exec> flux("flux", box.host.n_faces, fields::FieldLocation::Face, exec);
    u.fill_async(exec, 0);
    p.fill_async(exec, 0);

    si::Options opt;
    opt.density = 2;
    opt.max_iterations = channel ? 3 : (transient ? 50 : 1);
    opt.time_scheme = transient ? Scheme::Bdf2 : Scheme::Steady;
    opt.time_step = 0.125;
    opt.absolute_tolerance = 1.e-8;
    opt.pressure_linear.preconditioner = "NONE";
    opt.momentum_linear.preconditioner = "NONE";
    solvers::turbulence::Options sa;
    sa.scalar.time_scheme = which == Case::Time ? Scheme::BackwardEuler : opt.time_scheme;
    sa.scalar.time_step = opt.time_step;
    sa.scalar.outer.relaxation = transient ? 1 : 0.5;
    sa.scalar.linear.method = "FGMRES";
    sa.scalar.linear.preconditioner = "NONE";
    sa.relative_tolerance = 0;
    sa.absolute_tolerance = std::max(1.e-10, 64.0*Kokkos::epsilon_v<S>);
    if (which == Case::Tags) sa.scalar.field_tag = opt.velocity_tag;
    const auto m = device.mesh.view();
    const auto c = device.connectivity.view();
    const auto g = device.geometry.view();
    si::SimpleSolver<> flow(box.host, m, c, g, box.halo_plan(), u.view(), p.view(), du.view(), dp.view(),
                            flux.view(), opt, comm, exec);
    solvers::turbulence::SpalartAllmaras<> eq(box.host, m, c, g, box.halo_plan(),
        transport::UniformCoefficient<R>{R{0.125}}, sa, comm, exec);
    Kokkos::deep_copy(exec, eq.variable().component(0), channel ? S{0.25} : S{-1});
    const auto coupled = si::CoupledTransport{eq, turb::sa::boundary_view(boundary, R{0.25}, R{0.25})};
    si::SolveResult frozen;
    if (channel) {
        // Run the same three flow iterations with the initial viscosity held fixed.
        eq.begin(coupled.boundary, m, comm, exec, R{2}, 0, 0, 0);
        const auto reference = [&](bool full_stress) {
            auto control = opt;
            control.transpose_viscous = full_stress;
            u.fill_async(exec, 0);
            p.fill_async(exec, 0);
            si::SimpleSolver<> baseline(box.host, m, c, g, box.halo_plan(), u.view(), p.view(),
                                        du.view(), dp.view(), flux.view(), control, comm, exec);
            return baseline.solve_steady(boundary, eq.viscosity());
        };
        frozen = reference(true);
        const auto reduced = reference(false);
        check(frozen.history.size() >= 2, "the frozen reference needs two iterations");
        check(std::abs(frozen.history[0].total_momentum_residual - reduced.history[0].total_momentum_residual) > 1.e-5,
              "this channel distinguishes the transpose stress");
        u.fill_async(exec, 0);
        p.fill_async(exec, 0);
        du.fill_async(exec, 0);
        dp.fill_async(exec, 0);
    }
    const auto verify = [&](double expected) {
        const auto q = test::host_snapshot(exec, eq.variable().component(0));
        const auto mu = test::host_snapshot(exec, eq.eddy_viscosity().component(0));
        for (std::size_t i = 0; i < n; ++i) {
            test::near(static_cast<double>(q(i)), expected, std::max(1.e-9, 128.0*Kokkos::epsilon_v<S>), "signed SA state");
            check(mu(i) == 0, "negative SA has zero eddy viscosity");
        }
    };
    if (transient) {
        flow.initialize_history(boundary, 7);
        const double first = implicit_value(1, -1);
        const double second = implicit_value(1.5, 2*first + 0.5);
        for (int step = 0; step < 2; ++step) {
            const auto result = flow.advance(boundary, coupled);
            check(result.scheme == (step ? Scheme::Bdf2 : Scheme::BackwardEuler), "startup scheme");
            check(result.solve.converged && result.solve.iterations > 1, "SA controls convergence at rest");
            check(eq.history().size() == result.solve.history.size(), "one update per SIMPLE iteration");
            for (const auto& record : eq.history()) check(record.time == result.time, "one trial time");
            check(flow.accepted_steps() == static_cast<std::size_t>(step + 1), "one acceptance per step");
            verify(step ? second : first);
        }
    } else {
        const auto result = flow.solve_steady(boundary, coupled);
        check(eq.history().size() == result.history.size(), "matched histories");
        check(!result.converged, "SA must participate in the stopping decision");
        if (!channel) {
            // Newton halves the signed variable. Half relaxation gives -0.75.
            verify(-0.75);
            test::near(static_cast<double>(eq.history().front().residual),
                       std::sqrt(24.)*0.5*SA::Constants::cw1, std::max(1.e-10, 256.0*Kokkos::epsilon_v<S>), "rho*V*S");
            return;
        }
        const auto q = test::host_snapshot(exec, eq.variable().component(0));
        const auto mu = test::host_snapshot(exec, eq.eddy_viscosity().component(0));
        check(result.iterations == 3, "channel update count");
        test::near(result.history[0].total_momentum_residual, frozen.history[0].total_momentum_residual,
                   128.0*Kokkos::epsilon_v<S>, "first predictor uses the full initial stress");
        check(std::abs(result.history[1].total_momentum_residual - frozen.history[1].total_momentum_residual) > 1.e-5,
              "the next momentum predictor uses the new eddy viscosity");
        check(result.history.back().post_correction_continuity_residual < 1.e-4, "corrected flux conservation");
        for (std::size_t i = 0; i < n; ++i) {
            const auto expected = SA{}.eddy_viscosity({2, R{0.125}, 0, {}}, {q(i), {}});
            test::near(mu(i), expected, 128*Kokkos::epsilon_v<R>, "viscosity follows the updated variable");
        }
        check(mu(0) > 0 && q(0) != S{0.25}, "active eddy viscosity");
        for (LocalIndex f = box.host.n_inner_faces; f < box.host.n_faces; ++f) {
            const auto patch = box.host.face_patch[static_cast<std::size_t>(f)];
            if (patch == 2 || patch == 3) {
                const auto i = box.host.n_cells + f - box.host.n_inner_faces;
                check(mu(i) == 0 && q(i) == 0, "resolved wall");
            }
        }
    }
}

/// @brief Binds one case to the test runner.
/// @tparam Which Scenario selected by CTest.
/// @param exec Execution instance.
template<Case Which>
void execute(const Exec& exec) { run(exec, Which); }
} // namespace coupling_tests

/// @brief Runs one coupling test.
/// @param argc,argv Command-line arguments.
/// @return Test runner exit code.
int main(int argc, char** argv) {
    using namespace coupling_tests;
    using Entry = krona::test::Case;
    const std::array cases{
        Entry{"steady", execute<Case::Steady>}, Entry{"transient", execute<Case::Transient>},
        Entry{"channel", execute<Case::Channel>}, Entry{"reject_distance", execute<Case::Distance>},
        Entry{"reject_tags", execute<Case::Tags>}, Entry{"reject_time", execute<Case::Time>}};
    return krona::test::run(argc, argv, "solvers.turbulence", cases);
}
