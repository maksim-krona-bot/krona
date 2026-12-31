#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/physical/tabulated_config.hpp>
#include <krona/boundary/scalar/manager.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/euler/boundary.hpp>

#include <array>
#include <limits>
#include <type_traits>

namespace {

using namespace krona::test;
namespace bc = krona::boundary;
namespace ph = bc::physical;
namespace sc = bc::scalar;
namespace pr = bc::profile;
namespace grad = krona::numerics::gradient;
namespace thermo = krona::thermodynamics;
using R = krona::ComputeReal;
using Space = typename Exec::memory_space;
using Array = Kokkos::View<R*, Space>;
using Model = ph::Compressible<thermo::IdealGas<R>, ph::PerfectGasCharacteristics>;

constexpr auto mesh_data = krona::mesh::device::MeshData::FaceCells |
                           krona::mesh::device::MeshData::Geometry;
constexpr R tol = static_cast<R>(1e-5);

/// @brief Builds a mixed boundary catalog with an optional empty local partition.
/// @param empty When true, returns patch metadata with zero local cells and faces.
/// @return Synthetic host mesh part with grouped patches.
krona::mesh::host::MeshPart fixture(bool empty = false) {
    krona::mesh::host::MeshPart m;
    m.faces_grouped = true;
    m.patches = {{"first", "", ""}, {"second", "", ""}, {"empty", "", ""}};
    m.n_bfaces_g = 4;
    m.n_labeled_bfaces_g = 3;
    if (empty) return m;

    m.n_own = 2;
    m.n_cells = 3;
    m.n_faces = 4;
    m.face_owner = {0, 1, 0, 1};
    m.face_neigh = {-1, -1, -1, -1};
    m.face_patch = {0, 0, 1, -1};
    m.cell_centroid_x = {0, 2, 4};
    m.cell_centroid_y = m.cell_centroid_z = {0, 0, 0};
    m.cell_volume = {1, 1, 1};
    m.face_centroid_x = {1, 3, 2, 4};
    m.face_centroid_y = {0.5, -0.5, 0.25, 0.75};
    m.face_centroid_z = {0, 0, 0, 0};
    m.face_normal_x = {1, 1, 1, 1};
    m.face_normal_y = m.face_normal_z = {0, 0, 0, 0};
    m.face_area = {2, 3, 4, 5};
    return m;
}

/// @brief Owns primitive component arrays initialized to a valid reference state.
struct Fields {
    Array p; ///< Static pressure storage.
    Array u; ///< X-velocity component storage.
    Array v; ///< Y-velocity component storage.
    Array w; ///< Z-velocity component storage.
    Array T; ///< Temperature storage.

    /// @brief Allocates and fills all primitive components with reference values.
    /// @param exec Execution-space instance performing the initialization copies.
    /// @param n Number of entries allocated per component.
    Fields(const Exec& exec, std::size_t n)
        : p("p", n), u("u", n), v("v", n), w("w", n), T("T", n) {
        Kokkos::deep_copy(exec, p, R{100000});
        Kokkos::deep_copy(exec, u, R{100});
        Kokkos::deep_copy(exec, v, R{20});
        Kokkos::deep_copy(exec, w, R{30});
        Kokkos::deep_copy(exec, T, R{300});
    }

    /// @brief Borrows all five component views as a physical primitive bundle.
    /// @return Primitive component bundle compatible with boundary manager operations.
    auto views() const { return ph::primitive_components(p, u, v, w, T); }
};

/// @brief Binds the remaining labelled and unlabelled ranges for each profile test.
/// @tparam B Physical boundary manager type.
/// @param boundary Manager receiving default symmetry and adiabatic-wall bindings.
template<class B>
void rest(B& boundary) {
    boundary.set(1, ph::Symmetry{});
    boundary.set(2, ph::Symmetry{});
    boundary.set_unlabelled(ph::AdiabaticWall<R>{});
}

/// @brief Supplies wall temperature varying with tangential position and time.
struct Temperature {
    /// @brief Evaluates `350 + 10*y + 5*time`.
    template<class C>
    KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const {
        using T = std::remove_cvref_t<decltype(c.time)>;
        return T{350} + T{10} * c.y + T{5} * c.time;
    }
};

/// @brief Supplies a wall velocity varying with time and face position.
struct Velocity {
    /// @brief Evaluates `(0, time, y)`.
    template<class C>
    KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const {
        using T = std::remove_cvref_t<decltype(c.time)>;
        return ph::Vector<T>{T{0}, c.time, c.y};
    }
};

/// @brief Supplies an outward thermal flux varying with evaluation time.
struct Flux {
    /// @brief Evaluates `8 + 2*time`.
    template<class C>
    KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const {
        using T = std::remove_cvref_t<decltype(c.time)>;
        return T{8} + T{2} * c.time;
    }
};

/// @brief Aborts if isothermal filling reads an irrelevant temperature correction.
struct NoTemperatureOnFirstPatch {
    /// @brief Aborts if invoked on patch 0 faces (`c.face < 2`).
    KOKKOS_INLINE_FUNCTION R operator()(const bc::FaceContext<R>& c) const {
        if (c.face < 2)
            Kokkos::abort("Isothermal filling must not read temperature correction");
        return 0;
    }
};

/// @brief Stores the selected state in five columns of the boundary result.
struct Capture {
    Kokkos::View<R*[10], Space> values; ///< Output table holding face and exterior states.
    std::size_t column;                 ///< Starting column offset (`0` for face, `5` for exterior).

    /// @brief Writes pressure, velocity components, and temperature into five consecutive columns.
    KOKKOS_INLINE_FUNCTION void operator()(const bc::FaceContext<R>& c,
                                           const krona::flow::Primitive<R, true>& state) const {
        const auto b = c.boundary_index;
        values(b, column) = state.pressure;
        values(b, column + 1) = state.velocity.x;
        values(b, column + 2) = state.velocity.y;
        values(b, column + 3) = state.velocity.z;
        values(b, column + 4) = state.temperature;
    }
};

/// @brief Checks moving isothermal wall profiles and distinct physical/inviscid exterior states.
void walls_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto wall = ph::isothermal_wall<R>(Temperature{}, Velocity{});
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    Kokkos::View<R*[10], Space> result("traces", 4);
    const ph::Corrections correction{grad::NoCorrection{}, ph::ZeroVelocityIncrement{}, NoTemperatureOnFirstPatch{}};
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status, sc::NoFluxLaw{}, correction, R{2});
    const auto reader = ph::OwnerReader{fields.views()};
    boundary.evaluate_face_async(Capture{result, 0}, reader, status, sc::NoFluxLaw{}, correction, R{2});
    boundary.evaluate_exterior_async(Capture{result, 5}, reader, status, sc::NoFluxLaw{}, ph::Corrections<>{}, R{2});
    status.check();

    const auto T = host_snapshot(exec, fields.T);
    const auto q = host_snapshot(exec, result);
    near(T(3), R{365}, tol, "Analytic wall temperature at first face");
    near(T(4), R{355}, tol, "Analytic wall temperature at second face");
    for (std::size_t i = 0; i < 3; ++i)
        near(T(i), R{300}, tol, "Owned and ghost temperatures remain unchanged");
    near(q(0, 1), R{0}, tol, "No-slip face normal velocity");
    near(q(0, 2), R{2}, tol, "Profiled tangential wall velocity");
    near(q(0, 3), R{0.5}, tol, "Wall profile uses face coordinates");
    near(q(0, 6), R{-100}, tol, "Inviscid mirror reverses relative normal velocity");
    near(q(0, 7), R{20}, tol, "Inviscid tangential velocity stays interior");
    near(q(0, 9), R{300}, tol, "Wall temperature does not alter inviscid thermal state");
}

/// @brief Checks borrowed strided wall-temperature profiles and live buffer updates.
void arrays_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto range = layout.catalog().patches()[0].range;

    Kokkos::View<float*[2], Kokkos::LayoutRight, Space> temperature("strided", 2);
    auto component = Kokkos::subview(temperature, Kokkos::ALL(), 1);
    Kokkos::View<const float*, Kokkos::LayoutStride, Space> readonly = component;
    Kokkos::View<ph::Vector<R>*, Space> velocity("velocity", 2);

    const auto wall = ph::isothermal_wall<R>(pr::patch_values(range, readonly), pr::patch_values(range, velocity));
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    Kokkos::deep_copy(exec, temperature, -77.0f);
    Kokkos::deep_copy(exec, component, 360.0f);
    Kokkos::deep_copy(exec, velocity, ph::Vector<R>{R{0}, R{3}, R{4}});

    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
    near(host_snapshot(exec, fields.T)(3), R{360}, tol, "Const strided scalar profile");
    near(host_snapshot(exec, fields.v)(4), R{3}, tol, "Vector patch profile");

    Kokkos::deep_copy(exec, component, 380.0f);
    Kokkos::deep_copy(exec, velocity, ph::Vector<R>{R{0}, R{5}, R{6}});
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
    near(host_snapshot(exec, fields.T)(4), R{380}, tol, "Updated borrowed profile buffer");
    near(host_snapshot(exec, fields.v)(3), R{5}, tol, "Updated vector buffer");
    check(boundary.finalized(), "Content update needs no refinalization");
    near(host_snapshot(exec, temperature)(0, 0), -77.0f, 1e-6f, "Unselected input component preserved");
}

/// @brief Checks outward heat-flux conversion and face-specific tangential temperature correction.
void heat_flux_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto wall = ph::heat_flux_wall<R>(Flux{});
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.set_unlabelled(wall);
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    Array gx("gx", 2), gy("gy", 2), gz("gz", 2);
    Kokkos::deep_copy(exec, gx, R{0});
    Kokkos::deep_copy(exec, gy, R{4});
    Kokkos::deep_copy(exec, gz, R{0});

    // Only the temperature correction is active; the supplied law converts outward flux to gradient.
    const ph::Corrections correction{
        grad::NoCorrection{},
        ph::ZeroVelocityIncrement{},
        grad::GradientCorrection{grad::cell_gradients(gx, gy, gz)},
    };
    const auto law = krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<R>{2}};
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status, law, correction, R{2});
    status.check();

    const auto T = host_snapshot(exec, fields.T);
    near(T(3), R{296}, tol, "Flux-to-gradient conversion plus tangential correction");
    near(T(4), R{292}, tol, "Face-specific tangential offset");
    near(T(6), R{291}, tol, "Unlabelled heat-flux profile");
}

/// @brief Supplies a known inward velocity profile for incompressible inlet checks.
struct InletVelocity {
    /// @brief Evaluates `(-10, time, 1)`.
    KOKKOS_INLINE_FUNCTION ph::Vector<R> operator()(const bc::FaceContext<R>& c) const {
        return {-10, c.time, 1};
    }
};

/// @brief Checks profiled incompressible velocity/temperature with admissible negative gauge pressure.
void liquid_case(const Exec& exec) {
    using Liquid = ph::Incompressible<thermo::ThermalConstantDensity<R>, true>;
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto inlet = ph::velocity_inlet<R>(InletVelocity{}, Temperature{});
    ph::Manager<Liquid, Exec, R, decltype(inlet)> boundary(layout, Liquid{});
    rest(boundary);
    boundary.set(0, inlet);
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    Kokkos::deep_copy(exec, fields.p, R{-5});
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status, sc::NoFluxLaw{}, ph::Corrections<>{}, R{2});
    status.check();

    near(host_snapshot(exec, fields.p)(3), R{-5}, tol,
         "Incompressible pressure is extrapolated, including negative gauge values");
    near(host_snapshot(exec, fields.u)(3), R{-10}, tol, "Velocity inlet profile");
    near(host_snapshot(exec, fields.T)(3), R{365}, tol, "Velocity inlet temperature profile");
}

/// @brief Compares profiled characteristic factories against equivalent numeric conditions in a kernel.
/// @tparam T Floating-point scalar type under test.
/// @param exec Execution-space instance launching the kernel.
template<class T>
void direct_factories(const Exec& exec) {
    Kokkos::View<T*[8], Space> difference("factory_difference", 1);
    Kokkos::parallel_for("test/physical_factory_device", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        bc::FaceContext<T> c;
        c.nx = 1;
        c.distance = 1;
        c.area = 1;
        c.time = 2;
        c.x = 1;
        c.y = T{0.5};

        const auto model = ph::Compressible{thermo::IdealGas<T>{}, ph::PerfectGasCharacteristics{}};
        krona::flow::Primitive<T, true> inside{100000, {100, 20, 30}, 300};
        const auto outlet = ph::evaluate_face(ph::pressure_outlet<T>(pr::Constant<T>{90000}), c, inside, model);
        const auto base = ph::evaluate_face(ph::PressureOutlet<T>{90000, {}}, c, inside, model);
        difference(0, 0) = outlet.pressure - base.pressure;
        difference(0, 1) = outlet.velocity.x - base.velocity.x;

        inside.velocity = {-50, 0, 0};
        const auto total = ph::total_conditions_inlet<T>(pr::Constant<T>{130000}, T{330}, ph::Vector<T>{-2, 0, 0});
        const auto a = ph::evaluate_face(total, c, inside, model);
        const auto b = ph::evaluate_face(ph::TotalConditionsInlet<T>{130000, 330, {-1, 0, 0}, false}, c, inside, model);
        difference(0, 2) = a.velocity.x - b.velocity.x;

        const auto back = ph::total_backflow<T>(total);
        const auto reversed = ph::evaluate_face(ph::pressure_outlet<T>(T{90000}, back), c, inside, model);
        difference(0, 3) = reversed.pressure - a.pressure;

        const auto sup = ph::evaluate_face(ph::supersonic_inlet<T>(T{120000}, T{280}, ph::Vector<T>{-700, 0, 0}),
                                           c, inside, model);
        difference(0, 4) = sup.velocity.x - T{-700};

        const auto mach = ph::evaluate_face(ph::supersonic_mach_inlet<T>(T{120000}, T{280}, T{2}, ph::Vector<T>{-3, 0, 0}),
                                            c, inside, model);
        const auto numeric = ph::evaluate_face(ph::SupersonicInlet<T>{120000, 280, {}, 2, {-1, 0, 0}}, c, inside, model);
        difference(0, 5) = mach.velocity.x - numeric.velocity.x;

        const auto liquid = ph::Incompressible<thermo::ThermalConstantDensity<T>, true>{};
        inside.velocity = {-5, 1, 0};
        const auto reverse = ph::directional_backflow<T>(ph::Vector<T>{-2, 2, 0}, T{310});
        const auto liq = ph::evaluate_face(ph::pressure_outlet<T>(T{-10}, reverse), c, inside, liquid);
        difference(0, 6) = liq.velocity.y - T{5};
        difference(0, 7) = liq.temperature - T{310};
    });

    const auto h = host_snapshot(exec, difference);
    for (int c = 0; c < 8; ++c)
        near(h(0, c), T{0}, static_cast<T>(1e-3), "Profiled and numeric characteristic closures agree");
}

/// @brief Loads mixed scalar and vector profiles, including a reverse-flow reservoir.
void tabulated_case(const Exec& exec) {
    const auto comm = krona::mpi::CommView::world();
    const auto path = comm.rank() == 0 ? std::filesystem::path{"data/tabulated.toml"} : std::filesystem::path{};
    const auto config = ph::read_config(path, comm);
    auto host = fixture();
    host.rank = comm.rank();
    host.nprocs = comm.size();
    host.n_bfaces_g = 4 * static_cast<std::uint64_t>(comm.size());
    host.n_labeled_bfaces_g = 3 * static_cast<std::uint64_t>(comm.size());
    if (comm.rank() != 0)
        host.face_patch = {1, 1, 1, -1};

    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::TabulatedManager<Model, Exec, R> boundary(layout, Model{});
    ph::configure_tabulated(boundary, config, host, comm);
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    Kokkos::deep_copy(exec, fields.u, R{-50});
    Kokkos::deep_copy(exec, fields.v, R{0});
    Kokkos::deep_copy(exec, fields.w, R{0});
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();

    const auto temperature = host_snapshot(exec, fields.T);
    const auto uy = host_snapshot(exec, fields.v);
    if (comm.rank() == 0) {
        near(temperature(3), R{350}, tol, "First wall face CSV temperature");
        near(temperature(4), R{370}, tol, "Second wall face CSV temperature");
        near(uy(3), R{2}, tol, "First wall face CSV velocity component");
        near(uy(4), R{6}, tol, "Second wall face CSV velocity component");
    }

    bc::FaceContext<R> context;
    context.nx = 1;
    context.distance = 2;
    const krona::flow::Primitive<R, true> inside{100000, {-50, 0, 0}, 300};
    const ph::SupersonicInlet<R> inlet{120000, 280, {}, 4, {-1, 0, 0}};
    const auto reference_inlet = ph::evaluate_face(inlet, context, inside, Model{});
    near(host_snapshot(exec, fields.u)(5), reference_inlet.velocity.x, tol,
         "CSV Mach number selects the inlet velocity");

    ph::Backflow<R> backflow;
    backflow.mode = ph::BackflowMode::TotalConditions;
    backflow.reservoir = {130000, 380, {-1, 0, 0}, false};
    const auto reference_outlet = ph::evaluate_face(ph::PressureOutlet<R>{90000, backflow}, context, inside, Model{});
    near(temperature(6), reference_outlet.temperature, tol, "CSV reservoir temperature during backflow");
}

/// @brief Loads ambient data through both numeric and CSV-backed far-field bindings.
void far_field_config_case(const Exec& exec) {
    const auto config = ph::parse_config(R"toml(
[[boundary]]
patch_id = 0
name = "first"
[boundary.physical]
type = "FAR_FIELD"
pressure = 96000.0
temperature = "data/tabulated_temperature.csv"
mach = 2.0
direction = [-2.0, 0.0, 0.0]

[[boundary]]
patch_id = 1
name = "second"
[boundary.physical]
type = "FAR_FIELD"
pressure = 99000.0
temperature = 310.0
velocity = [-800.0, 2.0, 0.0]

[[boundary]]
patch_id = 2
name = "empty"
[boundary.physical]
type = "SYMMETRY"

[unlabelled.physical]
type = "SYMMETRY"
)toml");
    const auto host = fixture();
    const krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    const bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::TabulatedManager<Model, Exec, R> boundary(layout, Model{});
    ph::configure_tabulated(boundary, config, host, krona::mpi::CommView::world());
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    Kokkos::deep_copy(exec, fields.u, R{-700});
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();

    const auto temperature = host_snapshot(exec, fields.T);
    const auto ux = host_snapshot(exec, fields.u);
    const auto gas = Model{}.eos;
    near(temperature(3), R{350}, tol, "First far-field sample");
    near(temperature(4), R{370}, tol, "Second far-field sample");
    near(ux(3), R{-2} * gas.from_pT(R{96000}, R{350}).sound_speed, tol, "Far-field Mach and direction");
    near(temperature(5), R{310}, tol, "Constant far-field temperature");
    near(ux(5), R{-800}, tol, "Constant far-field velocity");
}

/// @brief Runs characteristic-factory equivalence checks in float and double.
void factories_case(const Exec& exec) {
    direct_factories<float>(exec);
    direct_factories<double>(exec);
}

/// @brief Checks scalar and physical managers share one catalog but retain independent fields.
void shared_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::Manager<Model, Exec> physical(layout, Model{});
    sc::Manager<Exec, R> scalar(layout);
    for (krona::mesh::PatchId p = 0; p < 3; ++p) {
        physical.set(p, ph::IsothermalWall<R>{350, {}});
        scalar.set(p, sc::FixedValue<R>{500});
    }
    physical.set_unlabelled(ph::AdiabaticWall<R>{});
    scalar.set_unlabelled(sc::NormalGradient<R>{0});
    physical.finalize();
    scalar.finalize();

    // Shared geometry/catalog ownership must not couple condition registration or field values.
    check(&physical.catalog() == &scalar.catalog(), "Scalar and physical managers share one catalog");
    Fields fields(exec, layout.required_field_size());
    Array q("scalar", layout.required_field_size());
    Kokkos::deep_copy(exec, q, R{20});
    krona::diagnostics::Status<Exec, ph::DiagnosticGroup, sc::DiagnosticGroup> status(exec);
    status.begin_async();
    physical.apply_async(fields.views(), status);
    scalar.apply_component_async(q, status);
    status.check();
    near(host_snapshot(exec, fields.T)(3), R{350}, tol, "Independent physical field");
    near(host_snapshot(exec, q)(3), R{500}, tol, "Independent scalar field");
}

/// @brief Checks captured wall-profile lambdas through rebinding and numeric/configuration replacement.
void lambda_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const R initial = 350;
    const auto provider = KOKKOS_LAMBDA(const bc::FaceContext<R>& c) { return initial + c.time; };
    const auto wall = ph::isothermal_wall<R>(provider);
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();

    Fields fields(exec, layout.required_field_size());
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status, sc::NoFluxLaw{}, ph::Corrections<>{}, R{2});
    status.check();
    near(host_snapshot(exec, fields.T)(3), R{352}, tol, "Captured lambda provider");

    boundary.set(0, wall);
    boundary.finalize(); // No assignment operator is required on the lambda.
    boundary.set(0, ph::IsothermalWall<R>{360, {}});
    boundary.finalize();
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
    near(host_snapshot(exec, fields.T)(3), R{360}, tol, "Replace profiled alternative with a numeric condition");

    ph::Configuration config;
    for (std::size_t p = 0; p < layout.catalog().patches().size(); ++p)
        config.patches.push_back({static_cast<krona::mesh::PatchId>(p), layout.catalog().patches()[p].name,
                                  ph::IsothermalWall<ph::InputParameter>{370.0, {}}});
    config.unlabelled = ph::AdiabaticWall<ph::InputParameter>{};
    boundary.configure(config);
    boundary.finalize();
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
    near(host_snapshot(exec, fields.T)(3), R{370}, tol,
         "Configuration assignment works with a nonassignable lambda alternative");
}

/// @brief Aborts if a mechanical-only Euler path evaluates a thermal wall parameter.
struct UnusedThermal {
    /// @brief Aborts unconditionally to verify thermal profiles are bypassed.
    template<class C>
    KOKKOS_INLINE_FUNCTION R operator()(const C&) const {
        Kokkos::abort("Inviscid mechanical mirror must not sample thermal parameters");
        return 0;
    }
};

/// @brief Checks inviscid mechanical mirrors never sample unused wall thermal profiles.
void mechanical_projection_case(const Exec& exec) {
    Array output("mirror", 2);
    Kokkos::parallel_for("test/mechanical_projection", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        bc::FaceContext<R> c;
        c.nx = 1;
        c.distance = 1;
        const krona::flow::Primitive<R, true> inside{100000, {100, 20, 30}, 300};
        const auto wall = ph::heat_flux_wall<R>(UnusedThermal{}, ph::Vector<R>{});
        const auto iso = ph::isothermal_wall<R>(UnusedThermal{}, ph::Vector<R>{});
        const auto a = krona::transport::euler::PreparedExterior{}(c, wall, inside, inside, Model{});
        const auto b = krona::transport::euler::EvaluatedExterior<>{}(c, iso, inside, inside, Model{});
        output(0) = a.velocity.x;
        output(1) = b.velocity.x;
    });
    const auto h = host_snapshot(exec, output);
    near(h(0), R{-100}, tol, "Prepared mirror bypasses wall heat flux");
    near(h(1), R{-100}, tol, "Evaluated mirror bypasses wall temperature");
}

/// @brief Counts wall-temperature samples for active and inactive condition alternatives.
struct Counter {
    Kokkos::View<int*, Space> calls; ///< Per-boundary-face sample counters.

    /// @brief Increments the counter for `c.boundary_index` and returns `350`.
    KOKKOS_INLINE_FUNCTION R operator()(const bc::FaceContext<R>& c) const {
        ++calls(c.boundary_index);
        return 350;
    }
};

/// @brief Checks each active wall parameter is sampled exactly once per face.
void once_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    Kokkos::View<int*, Space> calls("calls", 4);
    const auto wall = ph::isothermal_wall<R>(Counter{calls});
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();
    Fields fields(exec, layout.required_field_size());
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();

    const auto h = host_snapshot(exec, calls);
    equal(h(0), 1, "One parameter sample per first face");
    equal(h(1), 1, "One sample per second face");
    equal(h(2), 0, "Unassigned alternative is not sampled");
}

/// @brief Checks empty patch arrays and field views on an empty partition.
void empty_case(const Exec& exec) {
    const auto host = fixture(true);
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    Array empty("empty", 0);
    const auto wall = ph::isothermal_wall<R>(pr::patch_values(layout.catalog().patches()[0].range, empty));
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();
    Fields fields(exec, 0);
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
}

/// @brief Checks one rank with profile faces while another rank has no local boundary work.
void distributed_case(const Exec& exec) {
    int rank = 0;
    krona::mpi::check(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "rank");

    // Each rank performs only its local boundary work; the empty rank has no profile entries.
    if (rank == 0)
        arrays_case(exec);
    else
        empty_case(exec);
}

/// @brief Supplies a nonfinite physical parameter profile.
struct Invalid {
    /// @brief Returns NaN unconditionally to trigger validation.
    KOKKOS_INLINE_FUNCTION R operator()(const bc::FaceContext<R>&) const {
        return Kokkos::quiet_NaN_v<R>;
    }
};

/// @brief Rejects a nonfinite sampled wall-temperature profile.
void invalid_profile_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto wall = ph::isothermal_wall<R>(Invalid{});
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();
    Fields fields(exec, layout.required_field_size());
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
}

/// @brief Rejects a zero inlet-direction profile.
void invalid_direction_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto inlet = ph::total_conditions_inlet<R>(R{130000}, R{330}, pr::Constant{ph::Vector<R>{}});
    ph::Manager<Model, Exec, R, decltype(inlet)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, inlet);
    boundary.finalize();
    Fields fields(exec, layout.required_field_size());
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
}

/// @brief Rejects visitation after a boundary assignment invalidates finalization.
void dirty_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::Manager<Model, Exec, R> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, ph::IsothermalWall<R>{350, {}});
    boundary.finalize();
    boundary.set(0, ph::IsothermalWall<R>{360, {}});
    boundary.for_each_patch([](bc::PatchRange, const auto&) {});
}

/// @brief Rejects a wall-profile array shorter than its patch range.
void short_array_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    Array data("short", 1);
    const auto wall = ph::isothermal_wall<R>(pr::patch_values(layout.catalog().patches()[0].range, data));
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    boundary.set(0, wall);
}

/// @brief Rejects a wall profile attached to a different boundary range.
void wrong_range_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    Array data("one", 1);
    const auto wall = ph::isothermal_wall<R>(pr::patch_values(layout.catalog().unlabelled(), data));
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    boundary.set(1, wall);
}

/// @brief Rejects heat-flux walls without a constitutive law even on an empty partition.
void missing_law_case(const Exec& exec) {
    const auto host = fixture(true);
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto wall = ph::heat_flux_wall<R>(Flux{});
    ph::Manager<Model, Exec, R, decltype(wall)> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, wall);
    boundary.finalize();
    Fields fields(exec, 0);
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
}

/// @brief Rejects an incompressible velocity-inlet condition in a compressible manager.
void incompatible_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    const auto inlet = ph::velocity_inlet<R>(InletVelocity{}, Temperature{});
    ph::Manager<Model, Exec, R, decltype(inlet)> boundary(layout, Model{});
    boundary.set(0, inlet);
}

/// @brief Rejects a nonphysical owner state before constructing boundary values.
void interior_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::Manager<Model, Exec, R> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, ph::Symmetry{});
    boundary.finalize();
    Fields fields(exec, layout.required_field_size());
    Kokkos::deep_copy(exec, fields.p, R{-1});
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
}

/// @brief Produces a finite double correction unrepresentable in float destination storage.
struct HugeCorrection {
    /// @brief Returns `1e100` to trigger output overflow validation.
    KOKKOS_INLINE_FUNCTION double operator()(const bc::FaceContext<double>&) const { return 1e100; }
};

/// @brief Checks that an unrepresentable output component prevents all writes for its face.
void output_case(const Exec& exec) {
    using Liquid = ph::Incompressible<thermo::ConstantDensity<double>, false>;
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, double> layout(host, mesh.view(), exec);
    ph::Manager<Liquid, Exec, double> boundary(layout, Liquid{});
    for (int p = 0; p < 3; ++p)
        boundary.set(p, ph::Symmetry{});
    boundary.set_unlabelled(ph::Symmetry{});
    boundary.finalize();

    Kokkos::View<float*, Space> p("p", 7), u("u", 7), v("v", 7), w("w", 7);
    Kokkos::deep_copy(exec, p, 100.0f);
    Kokkos::deep_copy(exec, u, 1.0f);
    Kokkos::deep_copy(exec, v, 2.0f);
    Kokkos::deep_copy(exec, w, 3.0f);

    const ph::Corrections correction{HugeCorrection{}, ph::ZeroVelocityIncrement{}, grad::NoCorrection{}};
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(ph::primitive_components(p, u, v, w), status, sc::NoFluxLaw{}, correction);

    // Inspect the untouched face before the expected fatal status check.
    exec.fence();
    equal(host_snapshot(exec, u)(3), 1.0f, "An unrepresentable component skips the whole face write");
    status.check();
}

/// @brief Reports an explicit state error through the manager-provided error sink.
struct CheckedCustom {
    /// @brief Fails immediately with `Error::State` to verify custom error propagation.
    template<class Real, class Model, class Law, class Correction, class Errors>
    KOKKOS_INLINE_FUNCTION auto face(const bc::FaceContext<Real>&,
                                     krona::flow::Primitive<Real, Model::thermal> inside,
                                     const Model&, const Law&, const Correction&,
                                     const Errors& errors) const {
        errors.fail(ph::Error::State, "Custom boundary rejected its state");
        return inside;
    }
};

/// @brief Checks error reporting from a custom boundary with an explicit error sink.
void checked_custom_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::Manager<Model, Exec, R, CheckedCustom> boundary(layout, Model{});
    rest(boundary);
    boundary.set(0, CheckedCustom{});
    boundary.finalize();
    Fields fields(exec, layout.required_field_size());
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
}

/// @brief Rejects reversed outlet flow without an enabled backflow model.
void backflow_case(const Exec& exec) {
    const auto host = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(host, {.data = mesh_data}, exec);
    bc::BoundaryLayout<Exec, R> layout(host, mesh.view(), exec);
    ph::Manager<Model, Exec, R> boundary(layout, Model{});
    for (int p = 0; p < 3; ++p)
        boundary.set(p, ph::PressureOutlet<R>{90000, {}});
    boundary.set_unlabelled(ph::PressureOutlet<R>{90000, {}});
    boundary.finalize();
    Fields fields(exec, layout.required_field_size());
    Kokkos::deep_copy(exec, fields.u, R{-10});
    ph::Status<Exec> status(exec);
    status.begin_async();
    boundary.apply_async(fields.views(), status);
    status.check();
}

} // namespace

/// @brief Runs physical-profile cases or a selected validation failure.
int main(int argc, char** argv) {
    constexpr std::array cases{
        Case{"walls", walls_case},
        Case{"arrays", arrays_case},
        Case{"heat_flux", heat_flux_case},
        Case{"liquid", liquid_case},
        Case{"factories", factories_case},
        Case{"shared", shared_case},
        Case{"lambda", lambda_case},
        Case{"mechanical_projection", mechanical_projection_case},
        Case{"once", once_case},
        Case{"empty", empty_case},
        Case{"distributed", distributed_case},
        Case{"tabulated", tabulated_case},
        Case{"far_field_config", far_field_config_case},
        Case{"invalid_profile", invalid_profile_case},
        Case{"invalid_direction", invalid_direction_case},
        Case{"dirty", dirty_case},
        Case{"short_array", short_array_case},
        Case{"wrong_range", wrong_range_case},
        Case{"missing_law", missing_law_case},
        Case{"incompatible", incompatible_case},
        Case{"interior", interior_case},
        Case{"output", output_case},
        Case{"checked_custom", checked_custom_case},
        Case{"backflow", backflow_case},
    };
    return krona::test::run(argc, argv, "physical_profiles", cases);
}
