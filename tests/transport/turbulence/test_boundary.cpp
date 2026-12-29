#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>

#include <krona/boundary/physical/manager.hpp>
#include <krona/boundary/scalar/fill.hpp>
#include <krona/boundary/scalar/status.hpp>
#include <krona/transport/incompressible/boundary/temperature_boundary.hpp>
#include <krona/transport/scalar/convection/operator.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <solvers/incompressible/mesh_helpers.hpp>

#include <array>
#include <utility>
#include <variant>

namespace turbulence_boundary_tests {

using namespace krona;
using test::Exec;
using test::check;
namespace bp = boundary::physical;
namespace bs = boundary::scalar;
namespace ts = transport::scalar;
namespace cv = ts::convection;
namespace df = ts::diffusion;
namespace turb = transport::turbulence;
using R = ComputeReal;
using Face = boundary::FaceContext<R>;
using View = Kokkos::View<R*, Exec::memory_space>;
using Model = bp::Incompressible<thermodynamics::ConstantDensity<R>, true>;

/// @brief Permits reverse flow only at positive times.
struct OutletData {
    /// @brief Sets the thermal backflow state at one face.
    /// @param c Face geometry and evaluation time.
    /// @return Pressure and backflow settings.
    KOKKOS_INLINE_FUNCTION bp::PressureOutlet<R> operator()(const Face& c) const {
        if (c.time <= 0) return {};
        return {0, {bp::BackflowMode::DirectionTemperature, {}, {-1, 0, 0}, 295}};
    }
};

using Outlet = bp::Profiled<bp::PressureOutlet<R>, OutletData>;
using Manager = bp::Manager<Model, Exec, R, Outlet>;

/// @brief Checks that a view can borrow only a manager that stays alive.
/// @tparam T Manager reference or temporary.
template<class T>
concept CanBorrow = requires(T&& manager) { turb::sa::boundary_view(std::forward<T>(manager)); };
static_assert(CanBorrow<const Manager&> && !CanBorrow<Manager> && !CanBorrow<const Manager>);

/// @brief A box with unit cells and three faces across each end.
struct Box {
    mpi::CommView comm = mpi::CommView::world(); ///< Partitions split the box along x.
    test_incompressible::MeshFixture mesh = test_incompressible::make_quad_box_mesh(
        4, 3, 4, 3, 1, 0, 0, comm.rank(), comm.size()); ///< Unit face areas and half-cell wall distances.
    test_incompressible::DeviceFixture<Exec, R> device; ///< Shared geometry.
    Manager flow;                                      ///< Flow patches for all scalar views.
    View field;                                        ///< Owned cells, ghosts and boundary slots.

    /// @brief Sets one inlet, a profiled outlet, two walls, symmetry and slip.
    /// @param exec Execution instance shared by the test.
    explicit Box(const Exec& exec)
        : device(mesh, exec), flow(device.layout, Model{{R{1}}}), field("q", flow.required_field_size()) {
        flow.set(0, bp::VelocityInlet<R>{{1, 0, 0}, 310});
        flow.set(1, Outlet{OutletData{}});
        flow.set(2, bp::AdiabaticWall<R>{{1, 0, 0}});
        flow.set(3, bp::IsothermalWall<R>{320, {}});
        flow.set(4, bp::Symmetry{});
        flow.set(5, bp::SlipWall<R>{});
        flow.finalize();
        Kokkos::deep_copy(exec, field, R{3});
    }

    /// @brief Samples the projected face values without assembling convection.
    /// @tparam Boundary Scalar view of the flow patches.
    /// @param view Projection to evaluate.
    /// @param time Physical time of the sample.
    /// @return Host copy of the extended field.
    template<class Boundary>
    auto fill(const Boundary& view, R time) const {
        const auto& exec = flow.execution_space();
        bs::Status<Exec> status(exec);
        status.begin_async();
        bs::fill_component_async(view, field, status, {}, {}, time);
        (void)status.check();
        return test::host_snapshot(exec, field);
    }
};

/// @brief Inlet profile that can change sign in space and time.
struct Inlet {
    /// @brief Evaluates nu_tilde at the current point.
    /// @param c Face geometry and time.
    /// @return Signed prescribed value.
    KOKKOS_INLINE_FUNCTION R operator()(const Face& c) const { return 2*c.y - c.time; }
};

/// @brief Returns invalid data on purpose outside the single incoming outlet face.
struct Reverse {
    /// @brief Samples backflow on the bottom row only.
    /// @param c Face geometry and time.
    /// @return Incoming value or NaN on the other two rows.
    KOKKOS_INLINE_FUNCTION R operator()(const Face& c) const {
        return c.y < 1 ? -c.time - c.y : Kokkos::quiet_NaN_v<R>;
    }
};

/// @brief The outlet has inward, zero and outward flux at the same time.
struct Flux {
    /// @brief Returns a signed mass rate for a unit face.
    /// @tparam Context Face geometry used by the convection operator.
    /// @param c Face normal and coordinates.
    /// @return Integrated outward mass rate.
    template<class Context>
    KOKKOS_INLINE_FUNCTION R operator()(const Context& c) const {
        if (c.nx < 0) return -2;
        if (c.nx > 0) return c.y < 1 ? -1 : (c.y < 2 ? 0 : 1);
        return 0;
    }
};

/// @brief Assembles only boundary convection with the default inflow policy.
/// @tparam Boundary Scalar projection under test.
/// @param box Mesh and field storage.
/// @param view Scalar conditions on the shared patches.
/// @param time Physical evaluation time.
/// @return Owned residual on the host.
template<class Boundary>
auto convection(const Box& box, const Boundary& view, R time) {
    const auto& exec = view.execution_space();
    const cv::ConvectionOperator op(cv::ConvectionPlan<Exec, R>{
        box.device.mesh.view(), box.device.connectivity.view(), box.comm, exec});
    View residual("boundary convection", view.owned_cells());
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    op.add_boundary_residual_async(box.field, residual, view, status, Flux{}, {}, {}, time);
    (void)status.check();
    return test::host_snapshot(exec, residual);
}

/// @brief Checks that rebinding a wall and advancing time both reach the same view.
/// @param exec Execution instance for the test.
void faces(const Exec& exec) {
    Box box(exec);
    const auto view = turb::sa::boundary_view(box.flow, Inlet{}, Reverse{});
    const auto& m = box.mesh.host;
    for (const R time : {R{1}, R{4}}) {
        if (time == 4) {
            box.flow.set(3, bp::HeatFluxWall<R>{10, {}});
            check(!view.finalized(), "projection follows the physical manager");
            box.flow.finalize();
        }
        const auto q = box.fill(view, time);
        for (LocalIndex i = 0; i < m.n_cells; ++i) check(q(i) == 3, "cell and ghost values stay unchanged");
        for (LocalIndex f = m.n_inner_faces; f < m.n_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            const auto id = m.face_patch[k];
            const R expected = id == 0 ? 2*static_cast<R>(m.face_centroid_y[k]) - time :
                               (id == 2 || id == 3 ? 0 : 3);
            check(q(m.n_cells + f - m.n_inner_faces) == expected, "projected face value");
        }
    }
}

/// @brief Compares convection and diffusion against the balance of each unit cell.
/// @param exec Execution instance for the test.
void fluxes(const Exec& exec) {
    Box box(exec);
    const auto view = turb::sa::boundary_view(box.flow, Inlet{}, Reverse{});
    const auto& m = box.mesh.host;
    const df::DiffusionOperator op(df::DiffusionPlan<Exec, R>{box.device.mesh.view(),
        box.device.connectivity.view(), box.device.geometry.view(), box.comm, exec});
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<R>{1}};
    for (const R time : {R{1}, R{4}}) {
        const auto conv = convection(box, view, time);
        View residual("boundary diffusion", view.owned_cells());
        ts::AssemblyStatus<Exec> status(exec);
        status.begin_async();
        op.add_boundary_residual_async(box.field, residual, view, status, law, {}, time);
        (void)status.check();
        const auto diff = test::host_snapshot(exec, residual);
        for (std::size_t i = 0; i < view.owned_cells(); ++i) {
            const R x = static_cast<R>(m.cell_centroid_x[i]);
            const R y = static_cast<R>(m.cell_centroid_y[i]);
            const R inlet = 2*y - time;
            const R outlet = y < 1 ? -time - y : (y < 2 ? 0 : -3);
            check(conv(i) == (x < 1 ? 2*inlet : (x > 3 ? outlet : 0)), "signed mass flux selects inflow");
            const R wall = y < 1 || y > 2 ? -6 : 0;
            check(diff(i) == wall + (x < 1 ? 2*(inlet - 3) : 0), "only the inlet and walls diffuse");
        }
    }
}

/// @brief Gives two inlets different profiles and borrows one array in local face order.
/// @param exec Execution instance for the test.
void profiles(const Exec& exec) {
    Box box(exec);
    box.flow.set(1, bp::VelocityInlet<R>{{-1, 0, 0}, 300});
    box.flow.finalize();
    const auto range = box.flow.catalog().patches()[0].range;
    View data("inlet data", 3);
    auto h = Kokkos::create_mirror(data);
    for (std::size_t i = 0; i < 3; ++i) h(i) = -static_cast<R>(i + 1);
    Kokkos::deep_copy(exec, data, h);
    const auto values = boundary::profile::patch_values(range, data);
    const auto view = turb::sa::boundary_view(box.flow, [values](boundary::PatchRange r, const auto& emit) {
        if (r.patch_id == 0) emit(values);
        else emit(R{8});
    });
    const auto q = box.fill(view, 1);
    for (const auto& patch : view.catalog().patches()) {
        if (patch.range.patch_id > 1) continue;
        for (LocalIndex f = patch.range.begin; f < patch.range.end; ++f) {
            const R wanted = patch.range.patch_id == 0 ? -static_cast<R>(1 + f - range.begin) : R{8};
            check(q(box.mesh.host.n_cells + f - box.mesh.host.n_inner_faces) == wanted, "patch profile");
        }
    }
}

/// @brief Checks ambient inflow and both kinds of compressible inlet using physical patch types.
/// @param exec Execution instance for the test.
void open_faces(const Exec& exec) {
    Box box(exec);
    using Conditions = std::variant<std::monostate, bp::TotalConditionsInlet<R>, bp::SupersonicInlet<R>,
        bp::SupersonicOutlet, bp::FarField<R>, bp::PressureOutlet<R>, bp::Symmetry>;
    boundary::PatchManager<Manager::layout_type, Conditions> flow(box.device.layout);
    flow.set(0, bp::TotalConditionsInlet<R>{});
    flow.set(1, bp::FarField<R>{});
    flow.set(2, bp::SupersonicInlet<R>{});
    flow.set(3, bp::SupersonicOutlet{});
    flow.set(4, bp::PressureOutlet<R>{1, {bp::BackflowMode::TotalConditions, {}, {}, 0}});
    flow.set(5, bp::Symmetry{});
    flow.finalize();
    const auto view = turb::sa::boundary_view(flow, R{5}, R{7});
    view.for_each_patch([](boundary::PatchRange r, const auto& condition) {
        Face c{};
        c.distance = 1;
        const auto relation = bs::make_relation(condition, c, R{1});
        const bool inlet = r.patch_id == 0 || r.patch_id == 2;
        check(relation.face_value(9) == (inlet ? 5 : 10), "open face value with tangential correction");
        if (!inlet) check(relation.normal_gradient(9) == 0, "zero normal gradient");
        if (r.patch_id == 1 || r.patch_id == 4)
            check(cv::FixedValueInflow{}(c, condition) == (r.patch_id == 1 ? 5 : 7), "ambient or reservoir");
    });
}

/// @brief The temperature projection shares the scalar outlet rule.
/// @param exec Execution instance for the test.
void temperature(const Exec& exec) {
    Box box(exec);
    const auto view = transport::incompressible::temperature_boundary_view(box.flow);
    const auto conv = convection(box, view, 1);
    const auto q = box.fill(view, 1);
    const auto& m = box.mesh.host;
    for (std::size_t i = 0; i < view.owned_cells(); ++i) {
        const R x = static_cast<R>(m.cell_centroid_x[i]);
        const R y = static_cast<R>(m.cell_centroid_y[i]);
        check(conv(i) == (x < 1 ? 620 : (x > 3 ? (y < 1 ? 295 : (y < 2 ? 0 : -3)) : 0)), "thermal flux");
    }
    const auto outlet = view.catalog().patches()[1].range;
    for (LocalIndex f = outlet.begin; f < outlet.end; ++f)
        check(q(m.n_cells + f - m.n_inner_faces) == 3, "backflow does not change the diffusion value");
}

/// @brief An active inlet needs explicit data.
/// @param exec Execution instance for the test.
void reject_inlet(const Exec& exec) {
    Box box(exec);
    (void)box.fill(turb::sa::boundary_view(box.flow), 1);
}

/// @brief An outlet with no turbulence data must reject inward flux.
/// @param exec Execution instance for the test.
void reject_missing(const Exec& exec) {
    Box box(exec);
    (void)convection(box, turb::sa::boundary_view(box.flow, R{1}), 1);
}

/// @brief A supplied profile must respect the physical rejection policy at the current time.
/// @param exec Execution instance for the test.
void reject_reverse(const Exec& exec) {
    Box box(exec);
    (void)convection(box, turb::sa::boundary_view(box.flow, Inlet{}, Reverse{}), 0);
}

/// @brief A borrowed profile for a different patch must fail before launch.
/// @param exec Execution instance for the test.
void reject_range(const Exec& exec) {
    Box box(exec);
    View values("wrong outlet", 3);
    const auto wrong = boundary::profile::patch_values(box.flow.catalog().patches()[0].range, values);
    (void)box.fill(turb::sa::boundary_view(box.flow, R{1}, wrong), 1);
}
} // namespace turbulence_boundary_tests

/// @brief Runs one projection case.
/// @param argc,argv Test runner arguments.
/// @return Test process exit code.
int main(int argc, char** argv) {
    using namespace turbulence_boundary_tests;
    using krona::test::Case;
    const std::array cases{
        Case{"faces", faces}, Case{"fluxes", fluxes}, Case{"profiles", profiles},
        Case{"open", open_faces}, Case{"temperature", temperature}, Case{"reject_inlet", reject_inlet},
        Case{"reject_missing", reject_missing}, Case{"reject_reverse", reject_reverse}, Case{"reject_range", reject_range}};
    return krona::test::run(argc, argv, "transport.turbulence.boundary", cases);
}
