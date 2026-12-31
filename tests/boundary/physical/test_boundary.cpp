#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/scalar/config.hpp>
#include <krona/boundary/validate_combination.hpp>
#include <krona/boundary/physical/manager.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/transport/diffusion/isotropic.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

namespace {

using namespace krona::test;
namespace ph = krona::boundary::physical;
namespace thermo = krona::thermodynamics;
namespace scalar = krona::boundary::scalar;
using Real = krona::ComputeReal;
using Memory = typename Exec::memory_space;
using Array = Kokkos::View<Real*, Memory>;
using Gas = thermo::IdealGas<Real>;
using GasModel = ph::Compressible<Gas, ph::PerfectGasCharacteristics>;

constexpr Real tolerance = Real{512} *
    (std::numeric_limits<Real>::epsilon() +
     static_cast<Real>(std::numeric_limits<krona::GeometryReal>::epsilon()));

/// @brief Compares reference values using configured computation/geometry precision.
/// @tparam A Type of the computed value.
/// @tparam B Type of the reference value.
/// @param actual Computed value.
/// @param expected Expected reference value.
/// @param message Short description printed on failure.
/// @param factor Optional multiplier applied to the base relative/absolute tolerance.
template<class A, class B>
void close(A actual, B expected, const char* message, Real factor = 1) {
    near(static_cast<Real>(actual), static_cast<Real>(expected),
         factor * tolerance * std::max(Real{1}, Kokkos::abs(static_cast<Real>(expected))),
         message);
}

/// @brief Initializes the selected primitive component, including its sentinel values.
/// @tparam V Rank-1 Kokkos view writable from `exec`.
/// @param exec Execution-space instance performing staging copies.
/// @param v Destination component view.
/// @param value Constant assigned to the two owned cell slots.
template<class V>
void initialize_component(const Exec& exec, V v, Real value) {
    Array packed(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "test/primitive_component"), v.extent(0));
    auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, packed);
    Kokkos::deep_copy(host, Real{-777});
    if (host.extent(0) >= 3) {
        host(0) = value;
        host(1) = value;
        host(2) = 999;
    }
    Kokkos::deep_copy(exec, packed, host);
    Kokkos::deep_copy(exec, v, packed);
    exec.fence();
}

/// @brief Initializes valid owned states, a distinct ghost and untouched boundary/tail sentinels.
/// @tparam Views Primitive field-view bundle (thermal or non-thermal).
/// @param exec Execution-space instance performing staging copies.
/// @param fields Bundle of primitive component views to initialize.
template<class Views>
void initialize(const Exec& exec, Views fields) {
    initialize_component(exec, fields.pressure, Real{100000});
    initialize_component(exec, fields.u, Real{100});
    initialize_component(exec, fields.v, Real{20});
    initialize_component(exec, fields.w, Real{30});
    if constexpr (Views::thermal)
        initialize_component(exec, fields.temperature, Real{300});
}

/// @brief Builds physical wall/inlet/outlet ranges with an optional empty local partition.
/// @param empty When true, returns patch metadata with zero local cells and faces.
/// @return Synthetic host mesh part with grouped physical patches.
krona::mesh::host::MeshPart fixture(bool empty = false) {
    krona::mesh::host::MeshPart m;
    m.faces_grouped = true;
    m.patches = {
        {"iso", "wall", "BCWall"},
        {"adiabatic", "wall", "BCWall"},
        {"symmetry", "", "BCSymmetryPlane"},
        {"outlet", "", "BCOutflow"},
        {"inlet", "", "BCInflowSupersonic"},
        {"empty", "", "BCWall"},
    };
    m.n_bfaces_g = 6;
    m.n_labeled_bfaces_g = 5;
    if (empty) return m;

    m.n_own = 2;
    m.n_cells = 3;
    m.n_faces = 7;
    m.n_inner_faces = 1;
    m.n_internal_faces = 0;
    m.face_owner = {0, 0, 1, 0, 1, 0, 1};
    m.face_neigh = {2, -1, -1, -1, -1, -1, -1};
    m.face_patch = {-1, 0, 1, 2, 3, 4, -1};
    m.cell_centroid_x = {0, 0, 0};
    m.cell_centroid_y = {0, 0, 0};
    m.cell_centroid_z = {0, 0, 0};
    m.cell_volume = {1, 1, 1};
    m.face_centroid_x = {1, 1, 1, 1, 1, 1, 1};
    m.face_centroid_y = {0, krona::GeometryReal{0.25}, krona::GeometryReal{0.25},
                         0, 0, 0, krona::GeometryReal{0.25}};
    m.face_centroid_z = {0, 0, 0, 0, 0, 0, 0};
    m.face_normal_x = {1, 1, 1, 1, 1, 1, 1};
    m.face_normal_y = {0, 0, 0, 0, 0, 0, 0};
    m.face_normal_z = {0, 0, 0, 0, 0, 0, 0};
    m.face_area = {1, 2, 3, 4, 5, 6, 7};
    return m;
}

constexpr auto selection = krona::mesh::device::MeshData::FaceCells |
                           krona::mesh::device::MeshData::Geometry;

/// @brief Builds the ideal-gas model and characteristic policy used by reference conditions.
/// @return Default compressible ideal-gas model with perfect-gas characteristics.
GasModel gas_model() {
    return {Gas{}, ph::PerfectGasCharacteristics{}};
}

/// @brief Assigns the representative wall, symmetry, inlet, outlet and unlabelled conditions.
/// @tparam Manager Physical boundary manager type.
/// @param manager Manager to populate.
template<class Manager>
void configure(Manager& manager) {
    manager.set(0, ph::IsothermalWall<Real>{350, {}});
    manager.set(1, ph::AdiabaticWall<Real>{});
    manager.set(2, ph::Symmetry{});
    manager.set(3, ph::PressureOutlet<Real>{90000, {}});
    manager.set(4, ph::SupersonicInlet<Real>{120000, 280, {-700, 0, 0}});
    manager.set(5, ph::Symmetry{});
    manager.set_unlabelled(ph::HeatFluxWall<Real>{10, {}});
}

/// @brief Records invalid interior states inside a kernel without terminating the batch.
struct InteriorError {
    bool* failed; ///< Local result observed after primitive variable recovery.

    /// @brief Captures the diagnostic category.
    /// @param error Failure reported by the physical model.
    /// @param message Explanation supplied by the model.
    KOKKOS_INLINE_FUNCTION void fail(ph::Error error, const char* /*message*/) const {
        *failed = error == ph::Error::Interior;
    }
};

/// @brief Checks EOS inversions, thermodynamic identities and primitive/conservative round trips.
void thermodynamics_case(const Exec& exec) {
    auto gas = Gas{};
    gas.validate();
    Kokkos::View<Real*[13], Memory> result("thermodynamics", 1);
    Kokkos::parallel_for("test/thermodynamics", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        const auto q = gas.from_pT(Real{100000}, Real{300});
        const auto r = gas.from_rhoe(q.density, q.internal_energy);
        const auto s = gas.from_ps(q.pressure, q.entropy);
        const auto h = gas.from_hs(q.enthalpy, q.entropy);
        const auto d = gas.rhoe_derivatives(q.density, q.internal_energy);
        result(0, 0) = r.pressure;
        result(0, 1) = r.temperature;
        result(0, 2) = s.temperature;
        result(0, 3) = h.pressure;
        result(0, 4) = q.enthalpy - q.internal_energy;
        result(0, 5) = q.pressure / q.density;

        const Real step = q.density * static_cast<Real>(0.01);
        result(0, 6) = (gas.from_rhoe(q.density + step, q.internal_energy).pressure -
                        gas.from_rhoe(q.density - step, q.internal_energy).pressure) /
                       (Real{2} * step);
        result(0, 7) = d.dp_drho_e;

        const thermo::ThermalConstantDensity<Real> liquid{1000, 4200, 273};
        result(0, 8) = liquid.internal_energy(Real{300});
        result(0, 9) = liquid.enthalpy(Real{100000}, Real{300});

        const auto model = ph::Compressible{gas, ph::PerfectGasCharacteristics{}};
        const krona::flow::Primitive<Real, true> primitive{100000, {10, 20, 30}, 300};
        const auto restored = model.primitive(model.conservative(primitive));
        result(0, 10) = restored.pressure;
        result(0, 11) = restored.temperature;
        bool failed = false;
        (void)model.primitive(krona::flow::Conservative<Real>{}, InteriorError{&failed});
        result(0, 12) = failed ? Real{1} : Real{0};
    });

    const auto h = host_snapshot(exec, result);
    close(h(0, 0), Real{100000}, "rho,e -> pressure");
    close(h(0, 1), Real{300}, "rho,e -> temperature");
    close(h(0, 2), Real{300}, "p,s inversion");
    close(h(0, 3), Real{100000}, "h,s inversion");
    close(h(0, 4), h(0, 5), "h=e+p/rho");
    close(h(0, 6), h(0, 7), "EOS pressure derivative", Real{32});
    close(h(0, 8), Real{113400}, "Liquid internal energy reference");
    close(h(0, 9), Real{113500}, "Liquid pressure enthalpy term");
    close(h(0, 10), Real{100000}, "Conservative/primitive round trip");
    close(h(0, 11), Real{300}, "Kinetic energy removed before EOS inversion");
    close(h(0, 12), Real{1}, "Invalid density reported to the supplied handler");
}

/// @brief Checks physical boundary filling and preservation of owner, ghost and extra storage.
/// @tparam Layout Kokkos layout used for the velocity field (SoA or AoS).
/// @param exec Execution-space instance running setup and boundary kernels.
template<class Layout>
void wall_layout(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 11, krona::fields::FieldLocation::Custom, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 11, krona::fields::FieldLocation::Custom, exec);
    krona::fields::FieldStorage<Real, 3, Exec, Layout> velocity("u", 11, krona::fields::FieldLocation::Custom, exec);
    const auto fields = ph::primitive_views(p.view(), velocity.view(), T.view());
    initialize(exec, fields);

    Array gx("gx", 2), gy("gy", 2), gz("gz", 2);
    Kokkos::deep_copy(exec, gx, Real{0});
    Kokkos::deep_copy(exec, gy, Real{4});
    Kokkos::deep_copy(exec, gz, Real{0});

    const auto law = krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}};
    const auto correction = ph::Corrections{
        krona::numerics::gradient::NoCorrection{},
        ph::ZeroVelocityIncrement{},
        krona::numerics::gradient::GradientCorrection{krona::numerics::gradient::cell_gradients(gx, gy, gz)},
    };
    manager.finalize();
    manager.apply_async(fields, status, law, correction);

    const auto hp = host_snapshot(exec, fields.pressure);
    const auto ht = host_snapshot(exec, fields.temperature);
    const auto hu = host_snapshot(exec, velocity.view().kokkos_view());
    for (std::size_t i = 0; i < 3; ++i) {
        equal(hp(i), i == 2 ? Real{999} : Real{100000}, "Owned and MPI ghost pressure preserved");
        equal(ht(i), i == 2 ? Real{999} : Real{300}, "Owned and MPI ghost temperature preserved");
        equal(hu(i, 0), i == 2 ? Real{999} : Real{100}, "Owned and MPI ghost velocity preserved");
    }
    close(ht(3), Real{350}, "Isothermal physical face temperature");
    close(ht(4), Real{301}, "Corrected adiabatic face temperature");
    close(ht(8), Real{296}, "Heat flux sign, normal distance and tangential correction");
    close(hu(3, 0), Real{0}, "No slip x");
    close(hu(3, 1), Real{0}, "No slip y");
    close(hu(3, 2), Real{0}, "No slip z");
    close(hu(5, 0), Real{0}, "Symmetry removes normal velocity");
    close(hu(5, 1), Real{20}, "Symmetry retains tangential velocity");
    close(hp(6), Real{90000}, "Subsonic outlet pressure");
    close(hp(7), Real{120000}, "Supersonic prescribed pressure");
    close(ht(7), Real{280}, "Supersonic prescribed temperature");
    close(hu(7, 0), Real{-700}, "Supersonic prescribed velocity");
    for (std::size_t i = 9; i < 11; ++i) {
        equal(hp(i), Real{-777}, "Trailing pressure untouched");
        equal(ht(i), Real{-777}, "Trailing temperature untouched");
        for (int j = 0; j < 3; ++j)
            equal(hu(i, j), Real{-777}, "Trailing velocity untouched");
    }
    status.check();

    // Reuse the accepted traces. No heat law or condition evaluation is needed in this pass.
    krona::fields::FieldStorage<Real, 3, Exec, Layout> grad_t(
        "grad_t", 11, krona::fields::FieldLocation::Custom, exec);
    grad_t.fill_async(exec, Real{0});
    Kokkos::deep_copy(exec, grad_t.view().component(1), Real{4});
    status.begin_async();
    manager.apply_gradient_async(T.view().as_const(), grad_t.view(), status);
    status.check();
    const auto gt = host_snapshot(exec, grad_t.view().kokkos_view());
    const auto unchanged = host_snapshot(exec, fields.temperature);
    for (std::size_t i = 0; i < 11; ++i) {
        equal(unchanged(i), ht(i), "Gradient evaluation preserved all temperature values");
        equal(gt(i, 1), Real{4}, "Tangential derivative preserved");
        equal(gt(i, 2), Real{0}, "Second tangential derivative preserved");
        if (i < 3 || i >= 9) equal(gt(i, 0), Real{0}, "Cell, ghost and trailing derivatives preserved");
    }
    close(gt(3, 0), Real{49}, "Isothermal gradient includes the tangential correction");
    close(gt(4, 0), Real{0}, "Adiabatic wall has zero normal derivative");
    close(gt(8, 0), Real{-5}, "Heat-flux wall gradient agrees with the applied law");
}

/// @brief Exercises representative physical conditions with both SoA and AoS fields.
void walls_case(const Exec& exec) {
    wall_layout<Kokkos::LayoutLeft>(exec);
    wall_layout<Kokkos::LayoutRight>(exec);
}

/// @brief Stores a primitive state in the selected five columns of the face result.
struct Capture {
    Kokkos::View<Real*[10], Memory> result; ///< Output table storing face and exterior states side by side.
    std::size_t column;                     ///< Starting column offset (`0` for face, `5` for exterior).

    /// @brief Copies one primitive state into `result(c.boundary_index, column..column+4)`.
    /// @param c Boundary face context supplying `boundary_index`.
    /// @param state Evaluated primitive state.
    KOKKOS_INLINE_FUNCTION void operator()(const krona::boundary::FaceContext<Real>& c,
                                           const krona::flow::Primitive<Real, true>& state) const {
        const auto i = c.boundary_index;
        result(i, column) = state.pressure;
        result(i, column + 1) = state.temperature;
        result(i, column + 2) = state.velocity.x;
        result(i, column + 3) = state.velocity.y;
        result(i, column + 4) = state.velocity.z;
    }
};

/// @brief Checks physical traces and inviscid exterior states without filling boundary fields.
void evaluate_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    const auto fields = ph::primitive_views(p.view(), u.view(), T.view());
    initialize(exec, fields);

    Kokkos::View<Real*[10], Memory> result("result", 6);
    const auto law = krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}};
    manager.finalize();
    manager.evaluate_face_async(Capture{result, 0}, ph::OwnerReader{fields}, status, law);
    manager.evaluate_exterior_async(Capture{result, 5}, ph::OwnerReader{fields}, status);

    const auto h = host_snapshot(exec, result);
    const auto ht = host_snapshot(exec, fields.temperature);
    close(h(0, 1), Real{350}, "Physical wall trace is isothermal");
    close(h(0, 6), Real{300}, "Inviscid exterior keeps interior thermal state");
    close(h(0, 7), Real{-100}, "Inviscid wall mirror normal velocity");
    close(h(0, 8), Real{20}, "Inviscid wall keeps tangential velocity");
    close(h(2, 7), Real{-100}, "Symmetry mirror normal velocity");
    close(h(2, 8), Real{20}, "Symmetry mirror tangential velocity");
    for (std::size_t i = 3; i < 9; ++i)
        equal(ht(i), Real{-777}, "State callbacks leave the primitive boundary slots untouched");
    status.check();
}

template<class T>
concept HasTemperature = requires(T s) { s.temperature; };

/// @brief Checks nonthermal incompressible conditions without requiring a temperature member.
void incompressible_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    static_assert(!HasTemperature<krona::flow::Primitive<Real, false>>);

    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    const auto model = ph::Incompressible<thermo::ConstantDensity<Real>>{{1000}};
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<decltype(model), Exec> manager(manager_layout, model);
    for (int id = 0; id < 6; ++id)
        manager.set(id, ph::AdiabaticWall<Real>{});
    manager.set(2, ph::Symmetry{});
    manager.set(3, ph::PressureOutlet<Real>{-5, {}});
    manager.set(4, ph::VelocityInlet<Real>{{-3, 2, 1}, 0});
    manager.set_unlabelled(ph::AdiabaticWall<Real>{});

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec, Kokkos::LayoutRight> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    const auto fields = ph::primitive_views(p.view(), u.view());
    initialize(exec, fields);
    manager.finalize();
    manager.apply_async(fields, status);

    const auto hp = host_snapshot(exec, fields.pressure);
    const auto hu = host_snapshot(exec, fields.u);
    close(hp(6), Real{-5}, "Incompressible pressure may be gauge pressure");
    close(hu(7), Real{-3}, "Incompressible velocity inlet");
    status.check();
}

/// @brief Checks thermal incompressible walls, inlet temperature and outward heat-flux signs.
void thermal_liquid_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    using Model = ph::Incompressible<thermo::ThermalConstantDensity<Real>, true>;
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<Model, Exec> manager(manager_layout, Model{});
    for (int id = 0; id < 6; ++id)
        manager.set(id, ph::AdiabaticWall<Real>{});
    manager.set(0, ph::IsothermalWall<Real>{350, {}});
    manager.set(4, ph::VelocityInlet<Real>{{-3, 2, 1}, 280});
    manager.set_unlabelled(ph::HeatFluxWall<Real>{10, {}});

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    const auto fields = ph::primitive_views(p.view(), u.view(), T.view());
    initialize(exec, fields);
    manager.finalize();
    manager.apply_async(fields, status,
                        krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}});

    const auto ht = host_snapshot(exec, fields.temperature);
    close(ht(3), Real{350}, "Thermal incompressible isothermal wall");
    close(ht(4), Real{300}, "Thermal incompressible adiabatic wall");
    close(ht(7), Real{280}, "Thermal incompressible inlet temperature");
    close(ht(8), Real{295}, "Thermal incompressible outward heat flux");
    status.check();
}

// Interface test: the boundary layer cannot access a gamma member on this EOS.
/// @brief Hides gamma to test an EOS interface without direct ideal-gas member access.
struct WrappedGasEOS {
    Gas implementation; ///< Underlying ideal-gas EOS hidden behind the AcousticEOS interface.

    /// @brief Computes thermodynamic state from pressure and temperature.
    template<class S>
    KOKKOS_INLINE_FUNCTION auto from_pT(S p, S T) const {
        return implementation.from_pT(p, T);
    }

    /// @brief Computes thermodynamic state from density and specific internal energy.
    template<class S>
    KOKKOS_INLINE_FUNCTION auto from_rhoe(S rho, S e) const {
        return implementation.from_rhoe(rho, e);
    }
};

/// @brief Adapts characteristic closures explicitly to the wrapped EOS type.
struct WrappedCharacteristics {
    /// @brief Delegates inlet evaluation to `PerfectGasCharacteristics`.
    template<class R>
    KOKKOS_INLINE_FUNCTION auto inlet(const WrappedGasEOS& eos,
                                      const krona::boundary::FaceContext<R>& c,
                                      krona::flow::Primitive<R, true> s,
                                      ph::TotalConditionsInlet<R> data) const {
        return ph::PerfectGasCharacteristics{}.inlet(eos.implementation, c, s, data);
    }

    /// @brief Delegates outlet evaluation to `PerfectGasCharacteristics`.
    template<class R>
    KOKKOS_INLINE_FUNCTION auto outlet(const WrappedGasEOS& eos,
                                       const krona::boundary::FaceContext<R>& c,
                                       krona::flow::Primitive<R, true> s,
                                       R p) const {
        return ph::PerfectGasCharacteristics{}.outlet(eos.implementation, c, s, p);
    }
};

/// @brief Selects material parameters by owner cell rather than requiring face-sized arrays.
struct PerOwnerModel {
    static constexpr bool compressible = true;
    static constexpr bool thermal = true;
    static constexpr bool has_characteristics = true;
    Array gas_constants; ///< Per-owner gas constant values.

    /// @brief Ensures the test fixture supplies one gas constant per owned cell.
    void validate() const {
        check(gas_constants.extent(0) == 2, "Two owned material entries");
    }

    /// @brief Builds the opaque compressible model for the face's owner cell.
    template<class R, class C>
    KOKKOS_INLINE_FUNCTION auto at(const krona::boundary::FaceContext<R>& c, const C&) const {
        Gas gas;
        gas.gas_constant = gas_constants(static_cast<std::size_t>(c.owner));
        return ph::Compressible{WrappedGasEOS{gas}, WrappedCharacteristics{}};
    }
};

/// @brief Checks opaque EOS/characteristic policies and owner-dependent material selection.
void extension_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    static_assert(thermo::AcousticEOS<WrappedGasEOS, Real>);

    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    const auto constants = upload_values<Real>(exec, "R", {250, 1000});

    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<PerOwnerModel, Exec> manager(manager_layout, PerOwnerModel{constants});
    for (int id = 0; id < 6; ++id)
        manager.set(id, ph::Symmetry{});
    manager.set(0, ph::SupersonicInlet<Real>{100000, 300, {}, 2, {-1, 0, 0}});
    manager.set(1, ph::SupersonicInlet<Real>{100000, 300, {}, 2, {-1, 0, 0}});
    manager.set(3, ph::PressureOutlet<Real>{90000, {}});
    manager.set_unlabelled(ph::Symmetry{});

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    const auto fields = ph::primitive_views(p.view(), u.view(), T.view());
    initialize(exec, fields);
    manager.finalize();
    manager.apply_async(fields, status);

    const auto hu = host_snapshot(exec, fields.u);
    close(hu(3), -Real{2} * std::sqrt(static_cast<Real>(1.4) * Real{250} * Real{300}),
          "Per-owner EOS and Mach conversion");
    close(hu(4), Real{2} * hu(3), "Material provider selects the owner cell without a face array");
    const auto hp = host_snapshot(exec, fields.pressure);
    close(hp(6), Real{90000}, "Custom characteristic policy with opaque EOS");
    status.check();
}

/// @brief Characteristic policy returning a tiny negative normal speed to test roundoff acceptance.
struct NearStagnationOutlet : ph::PerfectGasCharacteristics {
    /// @brief Overrides outlet recovery with a `-4 * eps * a` normal velocity.
    KOKKOS_INLINE_FUNCTION krona::flow::Primitive<Real, true> outlet(
        const Gas& eos, const krona::boundary::FaceContext<Real>&,
        krona::flow::Primitive<Real, true> inside, Real pressure) const {
        const Real sound_speed = eos.from_pT(inside.pressure, inside.temperature).sound_speed;
        inside.pressure = pressure;
        inside.velocity.x = -Real{4} * Kokkos::epsilon_v<Real> * sound_speed;
        return inside;
    }
};

/// @brief Checks inlet/outlet invariants, sonic limits, oblique directions and explicit backflow modes.
void characteristic_case(const Exec& exec) {
    Kokkos::View<Real*[26], Memory> result("characteristics", 1);
    const auto model = gas_model();
    Kokkos::parallel_for("test/characteristics", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        krona::boundary::FaceContext<Real> c;
        c.nx = 1;
        c.distance = 1;
        const krona::flow::Primitive<Real, true> inside{100000, {100, 20, 30}, 300};
        const auto qi = model.thermodynamic(inside);

        // Subsonic outflow retains the outgoing entropy, acoustic invariant and tangential velocity.
        const auto out = ph::evaluate_face(ph::PressureOutlet<Real>{90000, {}}, c, inside, model);
        const auto qo = model.thermodynamic(out);
        result(0, 0) = out.pressure;
        result(0, 1) = qo.entropy - qi.entropy;
        result(0, 2) = out.velocity.x + Real{2} * qo.sound_speed / (model.eos.gamma - Real{1});
        result(0, 3) = inside.velocity.x + Real{2} * qi.sound_speed / (model.eos.gamma - Real{1});
        result(0, 4) = out.velocity.y;

        const auto choked = ph::evaluate_face(ph::PressureOutlet<Real>{1000, {}}, c, inside, model);
        result(0, 5) = choked.velocity.x / model.thermodynamic(choked).sound_speed;
        result(0, 6) = choked.pressure;

        auto sup = inside;
        sup.velocity.x = 700;
        result(0, 7) = ph::evaluate_face(ph::PressureOutlet<Real>{90000, {}}, c, sup, model).pressure;

        // Derive reservoir data from a known inlet state so recovered static values are independent references.
        const krona::flow::Primitive<Real, true> input{100000, {-100, 0, 0}, 300};
        const Real T0 = input.temperature + input.velocity.norm2() / (Real{2} * model.eos.cp());
        const Real p0 = input.pressure * Kokkos::pow(T0 / input.temperature,
                                                     model.eos.gamma / (model.eos.gamma - Real{1}));
        const ph::TotalConditionsInlet<Real> specified{p0, T0, {-1, 0, 0}, false};
        const auto inlet = ph::evaluate_face(specified, c, input, model);
        result(0, 8) = inlet.pressure;
        result(0, 9) = inlet.temperature;
        result(0, 10) = inlet.velocity.x;

        const auto qb = model.thermodynamic(inlet);
        const auto q0 = model.eos.from_pT(p0, T0);
        result(0, 11) = qb.enthalpy + inlet.velocity.norm2() / Real{2};
        result(0, 12) = q0.enthalpy;
        result(0, 13) = qb.entropy - q0.entropy;

        c.nx = Real{2} / 3;
        c.ny = Real{2} / 3;
        c.nz = Real{1} / 3;
        const auto oblique = ph::evaluate_face(specified, c, input, model);
        result(0, 14) = oblique.velocity.x;
        c.nx = 1;
        c.ny = 0;
        c.nz = 0;

        // Exercise explicit reservoir backflow separately from the default reversal rejection.
        ph::PressureOutlet<Real> reverse{90000, {}};
        reverse.backflow.mode = ph::BackflowMode::TotalConditions;
        reverse.backflow.reservoir = specified;
        result(0, 15) = ph::evaluate_face(reverse, c, input, model).velocity.x;

        const krona::flow::Primitive<Real, true> cold{100000, {-100, 0, 0}, 100};
        const auto sonic = ph::evaluate_face(ph::TotalConditionsInlet<Real>{200000, 1000, {-1, 0, 0}, true},
                                             c, cold, model);
        result(0, 16) = sonic.velocity.x / model.thermodynamic(sonic).sound_speed;

        // The incompressible backflow mode preserves normal flow and prescribes direction/temperature.
        const ph::Incompressible<thermo::ThermalConstantDensity<Real>, true> liquid{{1000, 4200, 273}};
        ph::PressureOutlet<Real> pressure{-10, {}};
        pressure.backflow.mode = ph::BackflowMode::DirectionTemperature;
        const Real inv = Real{1} / Kokkos::sqrt(Real{2});
        pressure.backflow.direction = {-inv, inv, 0};
        pressure.backflow.temperature = 290;
        const auto back = ph::evaluate_face(pressure, c,
                                            krona::flow::Primitive<Real, true>{0, {-3, 4, 0}, 300}, liquid);
        result(0, 17) = back.velocity.x;
        result(0, 18) = back.velocity.y;
        result(0, 19) = back.temperature;
        result(0, 20) = back.pressure;

        const ph::SupersonicInlet<Real> mach{100000, 300, {}, 2, {-1, 0, 0}};
        const auto imposed = ph::evaluate_face(mach, c, input, model);
        result(0, 21) = imposed.velocity.x / model.thermodynamic(imposed).sound_speed;

        // The reconstructed ramp trace has a tiny negative normal velocity at an outgoing boundary.
        const krona::flow::Primitive<Real, true> ramp{static_cast<Real>(2398.21987606),
            {static_cast<Real>(-2.84217094304e-14), 20, 0}, static_cast<Real>(318.564935526)};
        const ph::PressureOutlet<Real> ramp_outlet{static_cast<Real>(1669.4394), {}};
        const auto ramp_face = ph::evaluate_face(ramp_outlet, c, ramp, model);
        result(0, 22) = ramp_face.pressure;
        result(0, 23) = ramp_face.velocity.x;

        // A slightly negative result from the pressure closure itself must also be accepted.
        const ph::Compressible near_stagnation{Gas{}, NearStagnationOutlet{}};
        const auto stagnant_face = ph::evaluate_face(ph::PressureOutlet<Real>{90000, {}}, c, inside, near_stagnation);
        result(0, 24) = stagnant_face.pressure;
        result(0, 25) = stagnant_face.velocity.x;
    });

    const auto h = host_snapshot(exec, result);
    close(h(0, 0), Real{90000}, "Subsonic pressure condition");
    close(h(0, 1), Real{0}, "Outgoing entropy", Real{64});
    close(h(0, 2), h(0, 3), "Outgoing acoustic invariant");
    close(h(0, 4), Real{20}, "Outgoing tangent velocity");
    close(h(0, 5), Real{1}, "Outlet sonic limit");
    check(h(0, 6) > Real{1000}, "Choked outlet does not impose unreachable back pressure");
    close(h(0, 7), Real{100000}, "Supersonic outflow ignores prescribed pressure");
    close(h(0, 8), Real{100000}, "Total inlet exact pressure");
    close(h(0, 9), Real{300}, "Total inlet exact static temperature");
    close(h(0, 10), Real{-100}, "Total inlet exact speed");
    close(h(0, 11), h(0, 12), "Total enthalpy");
    close(h(0, 13), Real{0}, "Reservoir entropy", Real{64});
    close(h(0, 14), Real{-100}, "Oblique normal uses full speed in the energy equation");
    close(h(0, 15), Real{-100}, "Explicit reservoir backflow");
    close(h(0, 16), Real{-1}, "Explicit inlet choking");
    close(h(0, 17), Real{-3}, "Liquid backflow normal component");
    close(h(0, 18), Real{3}, "Liquid backflow direction");
    close(h(0, 19), Real{290}, "Liquid backflow temperature");
    close(h(0, 20), Real{-10}, "Liquid backflow pressure");
    close(h(0, 21), Real{-2}, "Mach inlet conversion");
    close(h(0, 22), static_cast<Real>(1669.4394), "Ramp outlet accepts a normal trace at roundoff");
    check(h(0, 23) > Real{0}, "Lower outlet pressure accelerates the ramp trace outward");
    close(h(0, 24), Real{90000}, "Outlet accepts a near-zero normal speed after pressure recovery");
    check(h(0, 25) < Real{0}, "Roundoff case exercises the negative sign after pressure recovery");
}

/// @brief Checks outlet policy flags from TOML on physical and inviscid face evaluations.
void supersonic_outlet_case(const Exec& exec) {
    const auto config = ph::parse_config(R"(
[[boundary]]
patch_id = 0
name = "strict"
[boundary.physical]
type = "SUPERSONIC_OUTLET"

[[boundary]]
patch_id = 1
name = "relaxed"
[boundary.physical]
type = "SUPERSONIC_OUTLET"
allow_subsonic = true
)");
    const auto strict = std::get<ph::SupersonicOutlet>(config.patches[0].condition);
    const auto relaxed = std::get<ph::SupersonicOutlet>(config.patches[1].condition);
    check(!strict.allow_subsonic && relaxed.allow_subsonic, "Parse both supersonic outlet policies");

    constexpr int cases = 5;
    Kokkos::View<int*[2], Memory> results("outlet_states", cases);
    using Group = ph::DiagnosticGroup;
    Kokkos::View<Group::value_type*[Group::size], Kokkos::LayoutRight, Memory> flags("outlet_errors", cases);
    const auto model = gas_model();
    Kokkos::parallel_for("test/supersonic_outlet", Kokkos::RangePolicy<Exec>(exec, 0, cases),
        KOKKOS_LAMBDA(int i) {
            krona::boundary::FaceContext<Real> c;
            c.nx = 1;
            krona::flow::Primitive<Real, true> inside{100000, {0, 20, 30}, 300};
            const auto a = static_cast<Real>(model.thermodynamic(inside).sound_speed);
            const Kokkos::Array<Real, cases> speeds{a, a / 2, a / 2, -Kokkos::epsilon_v<Real> * a, -a / 2};
            inside.velocity.x = speeds[i];
            const auto outlet = i < 2 ? strict : relaxed;
            bool failed = false;
            const krona::diagnostics::DeviceFlags<Group> case_flags{&flags(i, 0)};
            const krona::diagnostics::DeviceErrors errors{case_flags, failed};
            const auto check_state = [&](const auto& state) {
                if (failed) return 1;
                const bool copied = state.pressure == inside.pressure &&
                    state.temperature == inside.temperature &&
                    state.velocity.x == inside.velocity.x &&
                    state.velocity.y == inside.velocity.y &&
                    state.velocity.z == inside.velocity.z;
                return copied ? 0 : 2;
            };
            const auto face = ph::evaluate_face(outlet, c, inside, model,
                                                scalar::NoFluxLaw{}, ph::Corrections<>{}, errors);
            results(i, 0) = check_state(face);
            failed = false;
            const auto exterior = ph::evaluate_exterior(outlet, c, inside, model,
                                                        scalar::NoFluxLaw{}, ph::Corrections<>{}, errors);
            results(i, 1) = check_state(exterior);
        });

    const auto states = host_snapshot(exec, results);
    const auto diagnostics = host_snapshot(exec, flags);
    for (int i = 0; i < cases; ++i) {
        const int rejected = i == 1 || i == 4;
        equal(states(i, 0), rejected, "Physical face respects the outlet policy and copies accepted states");
        equal(states(i, 1), rejected, "Inviscid exterior respects the outlet policy and copies accepted states");
        equal(diagnostics(i, static_cast<std::size_t>(ph::Error::Characteristics)), rejected,
              "Rejected outlet flow reports a characteristic error");
    }
}

/// @brief Checks coupled velocity relations and correction-aware scalar thermal relations.
void relations_case(const Exec& exec) {
    Kokkos::View<Real*[9], Memory> result("relations", 1);
    Kokkos::parallel_for("test/relations", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        krona::boundary::FaceContext<Real> c;
        c.nx = Real{2} / 3;
        c.ny = Real{2} / 3;
        c.nz = Real{1} / 3;
        c.distance = 2;

        const ph::Vector<Real> owner{1, 2, 3}, increment{4, 5, 6}, wall{0, 1, 0};
        const auto r = ph::slip_relation(c, wall, increment);
        const auto n = ph::normal(c);
        const auto value = r.face_value(owner);
        const auto grad = r.normal_gradient(owner);
        result(0, 0) = value.dot(n);
        result(0, 1) = wall.dot(n);
        const auto tangential = value - n * value.dot(n);
        const auto expected = owner + increment - n * n.dot(owner + increment);
        result(0, 2) = (tangential - expected).norm2();
        result(0, 3) = (grad - n * grad.dot(n)).norm2();

        const auto no = ph::no_slip_relation(c, wall, increment);
        result(0, 4) = (no.face_value(owner) - wall).norm2();
        result(0, 5) = (no.normal_gradient(owner) - (wall - owner - increment) * Real{0.5}).norm2();

        const auto iso = ph::wall_temperature_relation(ph::IsothermalWall<Real>{350, {}}, c, Real{2},
                                                       scalar::NoFluxLaw{});
        result(0, 6) = iso.normal_gradient(300);

        const auto flux = ph::wall_temperature_relation(
            ph::HeatFluxWall<Real>{10, {}}, c, Real{2},
            krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}});
        result(0, 7) = flux.face_value(300);
        result(0, 8) = flux.normal_gradient(300);
    });

    const auto h = host_snapshot(exec, result);
    close(h(0, 0), h(0, 1), "Slip prescribed normal velocity");
    for (int j = 2; j <= 5; ++j)
        close(h(0, j), Real{0}, "Coupled velocity value/gradient relation");
    close(h(0, 6), Real{24}, "Temperature Dirichlet normal derivative");
    close(h(0, 7), Real{292}, "Heat-flux relation face value");
    close(h(0, 8), Real{-5}, "Heat-flux relation gradient");
}

/// @brief Inspects registered condition alternatives without evaluating physical states.
struct RawVisitor {
    Array result; ///< Per-boundary-face output encoding area, time, and condition tag.

    /// @brief Records area, time, and an extra offset for `HeatFluxWall` faces.
    template<class Condition>
    KOKKOS_INLINE_FUNCTION void operator()(const krona::boundary::FaceContext<Real>& c,
                                           const Condition&) const {
        result(c.boundary_index) =
            c.area + c.time + (std::is_same_v<Condition, ph::HeatFluxWall<Real>> ? Real{10} : Real{0});
    }
};

/// @brief Checks raw condition visitation independently of field values and constitutive laws.
void visitation_case(const Exec& exec) {
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    int calls = 0;
    manager.finalize();
    manager.for_each_patch([&](krona::boundary::PatchRange, const auto&) { ++calls; });
    equal(calls, 6, "Skip locally empty patch and include unlabelled interval");

    Array result("raw", 6);
    manager.finalize();
    manager.for_each_face_async(RawVisitor{result}, Real{3});
    const auto h = host_snapshot(exec, result);
    for (std::size_t i = 0; i < 6; ++i)
        close(h(i), static_cast<Real>(i + 5) + (i == 5 ? Real{10} : Real{0}),
              "Raw visitation needs no state or flux law");
}

/// @brief Checks TOML parsing, ID/name binding, aliases and file-driven physical filling.
void configuration_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto loaded = ph::read_config(KRONA_PHYSICAL_TEST_DATA, krona::mpi::CommView::world());
    std::ifstream input(KRONA_PHYSICAL_TEST_DATA);
    check(input.is_open(), "Open physical TOML fixture");
    const std::string text{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    const auto parsed = ph::parse_config(text);

    equal(parsed.patches.size(), std::size_t{6}, "Parse physical patch count");
    check(std::holds_alternative<ph::IsothermalWall<ph::InputParameter>>(parsed.patches[0].condition),
          "Physical type selects physical condition");
    const auto& wall = std::get<ph::IsothermalWall<ph::InputParameter>>(parsed.patches[0].condition);
    close(std::get<double>(wall.temperature), 350,
          "Physical temperature parameter");
    check(std::holds_alternative<ph::HeatFluxWall<ph::InputParameter>>(*loaded.unlabelled),
          "Unlabelled physical type");

    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    auto shuffled = loaded;
    std::swap(shuffled.patches.front(), shuffled.patches.back());
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model(), shuffled);
    equal(manager.required_field_size(), std::size_t{9}, "Configuration bound by ID and name");

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    const auto fields = ph::primitive_views(p.view(), u.view(), T.view());
    initialize(exec, fields);
    manager.finalize();
    manager.apply_async(fields, status,
                        krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}});

    const auto ht = host_snapshot(exec, fields.temperature);
    const auto hp = host_snapshot(exec, fields.pressure);
    close(ht(3), Real{350}, "Real file drives wall fill");
    close(hp(6), Real{90000}, "Real file drives outlet fill");
    close(ht(8), Real{295}, "Real file drives unlabelled flux fill");

    const auto total = ph::parse_config(
        "[[boundary]]\npatch_id=0\nname='a'\n[boundary.physical]\ntype='TOTAL_CONDITIONS_INLET'\n"
        "total_pressure=120000\ntotal_temperature=350\ndirection=[-1,0,0]\n");
    check(std::holds_alternative<ph::TotalConditionsInlet<ph::InputParameter>>(total.patches[0].condition),
          "Read total conditions using their full names");
    status.check();
}

/// @brief Checks valid bindings with no local dispatch or field storage.
void empty_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture(true);
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 0, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 0, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 0, krona::fields::FieldLocation::CellExtnd, exec);
    manager.finalize();
    manager.apply_async(ph::primitive_views(p.view(), u.view(), T.view()), status,
                        krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}});

    int calls = 0;
    manager.finalize();
    manager.for_each_patch([&](krona::boundary::PatchRange, const auto&) { ++calls; });
    equal(calls, 0, "Empty local ranges do not dispatch");
    exec.fence();
    status.check();
}

/// @brief Supplies a custom time-dependent wall condition for parameter-lifetime checks.
struct TimedWall {
    /// @brief Evaluates an adiabatic wall moving with velocity `(c.time, 0, 0)`.
    template<class R, class Model, class Law, class Correction, class Errors>
    KOKKOS_INLINE_FUNCTION auto face(const krona::boundary::FaceContext<R>& c,
                                     krona::flow::Primitive<R, Model::thermal> inside,
                                     const Model& model, const Law& law,
                                     const Correction& correction, const Errors& errors) const {
        return ph::evaluate_face(ph::AdiabaticWall<R>{{c.time, 0, 0}}, c, inside,
                                 model, law, correction, errors);
    }
};

/// @brief Checks custom time-dependent conditions and copied parameters across queued applications.
void custom_case(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec, Real, TimedWall> manager(manager_layout, gas_model());
    configure(manager);
    manager.set(0, TimedWall{});

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    const auto fields = ph::primitive_views(p.view(), u.view(), T.view());
    initialize(exec, fields);
    const auto law = krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}};

    manager.finalize();
    manager.apply_async(fields, status, law, ph::Corrections<>{}, Real{4});
    manager.set(0, ph::AdiabaticWall<Real>{{8, 0, 0}});
    const auto before = host_snapshot(exec, fields.u);
    close(before(3), Real{4}, "Custom condition sees face time and copied binding");

    manager.finalize();
    manager.apply_async(fields, status, law);
    const auto after = host_snapshot(exec, fields.u);
    close(after(3), Real{8}, "Updated binding used by later submissions");
    status.check();
}

/// @brief Checks a nonempty and an empty MPI rank finish their local boundary work.
void distributed_case(const Exec& exec) {
    int rank = 0;
    int ranks = 0;
    krona::mpi::check(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "rank");
    krona::mpi::check(MPI_Comm_size(MPI_COMM_WORLD, &ranks), "size");
    equal(ranks, 2, "Use two ranks");
    if (rank == 0)
        walls_case(exec);
    else
        empty_case(exec);
    int one = 1;
    int total = 0;
    krona::mpi::check(MPI_Allreduce(&one, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD), "join");
    equal(total, 2, "Empty rank joins normally");
}

/// @brief Constructs deliberately invalid characteristic cases inside a device kernel.
/// @tparam Which Selector picking which invalid characteristic contract to violate.
template<int Which>
struct RejectDevice {
    GasModel model; ///< Gas model passed into the evaluated boundary condition.

    /// @brief Triggers the selected invalid characteristic condition.
    KOKKOS_INLINE_FUNCTION void operator()(int) const {
        krona::boundary::FaceContext<Real> c;
        c.nx = 1;
        c.distance = 1;
        krona::flow::Primitive<Real, true> s{100000, {-100, 0, 0}, 300};
        if constexpr (Which == 0)
            (void)ph::evaluate_face(ph::PressureOutlet<Real>{90000, {}}, c, s, model);
        if constexpr (Which == 1)
            (void)ph::evaluate_face(ph::SupersonicInlet<Real>{100000, 300, {-10, 0, 0}}, c, s, model);
        if constexpr (Which == 2)
            (void)ph::evaluate_face(ph::TotalConditionsInlet<Real>{200000, 400, {1, 0, 0}, false}, c, s, model);
        if constexpr (Which == 3) {
            s.temperature = 100;
            (void)ph::evaluate_face(ph::TotalConditionsInlet<Real>{200000, 1000, {-1, 0, 0}, false}, c, s, model);
        }
    }
};

/// @brief Launches and completes one deliberately invalid characteristic condition.
/// @tparam Which Selector forwarded to `RejectDevice`.
/// @param exec Execution-space instance launching the kernel.
template<int Which>
void reject_device(const Exec& exec) {
    Kokkos::parallel_for("test/reject", Kokkos::RangePolicy<Exec>(exec, 0, 1), RejectDevice<Which>{gas_model()});
    exec.fence();
}

/// @brief Rejects outlet flow reversal without an enabled backflow model.
void reject_reverse(const Exec& exec) { reject_device<0>(exec); }

/// @brief Rejects a declared supersonic inlet whose prescribed velocity is subsonic.
void reject_supersonic(const Exec& exec) { reject_device<1>(exec); }

/// @brief Rejects a total-condition inlet direction pointing out of the domain.
void reject_direction(const Exec& exec) { reject_device<2>(exec); }

/// @brief Rejects a sonic inlet solution when choking is not enabled.
void reject_choking(const Exec& exec) { reject_device<3>(exec); }

/// @brief Rejects thermal wall conditions for a nonthermal model.
void reject_no_temperature(const Exec& exec) {
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    const auto model = ph::Incompressible<thermo::ConstantDensity<Real>>{};
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<decltype(model), Exec> manager(manager_layout, model);
    manager.set(0, ph::IsothermalWall<Real>{300, {}});
}

/// @brief Rejects characteristic outlet conditions without a compatible characteristic policy.
void reject_no_characteristics(const Exec& exec) {
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    const ph::Compressible<Gas> model{Gas{}, ph::NoCharacteristics{}};
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<decltype(model), Exec> manager(manager_layout, model);
    manager.set(0, ph::PressureOutlet<Real>{100000, {}});
}

/// @brief Rejects thermal-flux filling without a constitutive law.
void reject_missing_law(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    krona::fields::FieldStorage<Real, 1, Exec> p("p", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 1, Exec> T("T", 9, krona::fields::FieldLocation::CellExtnd, exec);
    krona::fields::FieldStorage<Real, 3, Exec> u("u", 9, krona::fields::FieldLocation::CellExtnd, exec);
    manager.finalize();
    manager.apply_async(ph::primitive_views(p.view(), u.view(), T.view()), status);
    status.check();
}

/// @brief Rejects finalization with unassigned boundary ranges.
void reject_missing_binding(const Exec& exec) {
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    manager.finalize();
    manager.for_each_patch([](krona::boundary::PatchRange, const auto&) {});
}

/// @brief Rejects conflicting physical and scalar temperature specifications.
void reject_conflict(const Exec&) {
    const krona::boundary::Configuration input{krona::configuration::Document::parse(
        "[[boundary]]\npatch_id=0\nname='a'\n[boundary.physical]\ntype='ADIABATIC_WALL'\n"
        "[boundary.scalar.temperature]\ntype='ZERO_GRADIENT'\n")};
    const auto flow = ph::decode_config(input);
    const auto temperature = scalar::decode_config(input, "temperature");
    krona::boundary::validate_combination<GasModel>(flow, temperature);
}

/// @brief Rejects an unknown physical condition type.
void reject_unknown(const Exec&) {
    (void)ph::parse_config("[[boundary]]\npatch_id=0\nname='a'\n[boundary.physical]\ntype='UNKNOWN'\n");
}

/// @brief Rejects misspelled or extra physical-condition TOML keys.
void reject_typo(const Exec&) {
    (void)ph::parse_config(
        "[[boundary]]\npatch_id=0\nname='a'\n[boundary.physical]\ntype='ISOTHERMAL_WALL'\n"
        "temperature=300\ntemperatur=300\n");
}

/// @brief Rejects duplicate physical patch entries.
void reject_duplicate(const Exec&) {
    const std::string t = "[[boundary]]\npatch_id=0\nname='a'\n[boundary.physical]\ntype='SYMMETRY'\n";
    (void)ph::parse_config(t + t);
}

/// @brief Rejects configured patch names inconsistent with mesh IDs.
void reject_name(const Exec& exec) {
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    auto config = ph::read_config(KRONA_PHYSICAL_TEST_DATA, krona::mpi::CommView::world());
    config.patches[0].name = "wrong";
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model(), config);
    manager.finalize();
}

/// @brief Rejects one primitive component shorter than the extended field range.
void reject_short_field(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    Array p("short", 8), u("u", 9), v("v", 9), w("w", 9), T("T", 9);
    manager.finalize();
    manager.apply_async(ph::primitive_components(p, u, v, w, T), status,
                        krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}});
    status.check();
}

/// @brief Rejects thermal correction gradients shorter than the owned-cell range.
void reject_short_correction(const Exec& exec) {
    ph::Status<Exec> status(exec);
    status.begin_async();
    const auto m = fixture();
    krona::mesh::device::MeshStorage<Exec> mesh(m, {.data = selection}, exec);
    krona::boundary::BoundaryLayout<Exec, Real> manager_layout(m, mesh.view(), exec);
    ph::Manager<GasModel, Exec> manager(manager_layout, gas_model());
    configure(manager);

    Array p("p", 9), u("u", 9), v("v", 9), w("w", 9), T("T", 9);
    Array gx("gx", 1), gy("gy", 2), gz("gz", 2);
    const auto correction = ph::Corrections{
        krona::numerics::gradient::NoCorrection{},
        ph::ZeroVelocityIncrement{},
        krona::numerics::gradient::GradientCorrection{krona::numerics::gradient::cell_gradients(gx, gy, gz)},
    };
    manager.finalize();
    manager.apply_async(ph::primitive_components(p, u, v, w, T), status,
                        krona::transport::IsotropicDiffusion{krona::transport::UniformCoefficient<Real>{2}},
                        correction);
    status.check();
}

} // namespace

/// @brief Runs physical boundary cases or one explicitly selected contract failure.
int main(int argc, char** argv) {
    const std::array cases{
        Case{"thermodynamics", thermodynamics_case},
        Case{"walls", walls_case},
        Case{"evaluate", evaluate_case},
        Case{"incompressible", incompressible_case},
        Case{"thermal_liquid", thermal_liquid_case},
        Case{"extension", extension_case},
        Case{"characteristics", characteristic_case},
        Case{"supersonic_outlet", supersonic_outlet_case},
        Case{"relations", relations_case},
        Case{"visitation", visitation_case},
        Case{"configuration", configuration_case},
        Case{"empty", empty_case},
        Case{"custom", custom_case},
        Case{"distributed", distributed_case},
        Case{"reject_reverse", reject_reverse},
        Case{"reject_supersonic", reject_supersonic},
        Case{"reject_direction", reject_direction},
        Case{"reject_choking", reject_choking},
        Case{"reject_no_temperature", reject_no_temperature},
        Case{"reject_no_characteristics", reject_no_characteristics},
        Case{"reject_missing_law", reject_missing_law},
        Case{"reject_missing_binding", reject_missing_binding},
        Case{"reject_conflict", reject_conflict},
        Case{"reject_unknown", reject_unknown},
        Case{"reject_typo", reject_typo},
        Case{"reject_duplicate", reject_duplicate},
        Case{"reject_name", reject_name},
        Case{"reject_short_field", reject_short_field},
        Case{"reject_short_correction", reject_short_correction},
    };
    return krona::test::run(argc, argv, "physical_boundary", cases);
}
