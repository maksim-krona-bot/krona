#include "models.hpp"

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/numerics/viscous/constitutive.hpp>
#include <krona/transport/assembly/views.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/transport/diffusion/sum_coefficient.hpp>
#include <krona/transport/properties/properties.hpp>
#include <krona/transport/properties/sum.hpp>
#include <krona/transport/turbulence/diagnostics.hpp>
#include <krona/transport/turbulence/fields.hpp>

#include <array>
#include <limits>

namespace turbulence_tests {

using namespace krona;
using test::check;
using test::near;
using test::Exec;
using Space = Exec::memory_space;
namespace p = transport::properties;

/// @brief Tests orientation, normalization and the expansion part of the strain.
void kinematics(const Exec&) {
    const v::VelocityGradient<R> shear{0, 4, 0, 0, 0, 0, 0, 0, 0};
    const auto w = v::rotation_rate(shear);
    check(v::strain_rate(shear).xy == 2 && w(0, 1) == 2 && w(1, 0) == -2, "shear orientation");
    check(v::strain_magnitude(shear) == 4 && v::rotation_magnitude(shear) == 4, "simple shear");
    const v::VelocityGradient<R> rotation{0, -2, 3, 2, 0, -4, -3, 4, 0};
    check(v::rotation_magnitude_squared(rotation) == 116 && v::strain_magnitude_squared(rotation) == 0,
          "rigid rotation about an oblique axis");
    const v::VelocityGradient<R> expansion{2, 0, 0, 0, 2, 0, 0, 0, 2};
    check(v::divergence(expansion) == 6 && v::strain_magnitude_squared(expansion) == 24 &&
          v::rotation_magnitude_squared(expansion) == 0, "isotropic expansion");
}

/// @brief Checks product rule, source correction order and the complete local derivative.
void formulation(const Exec&) {
    const Flow f{3, 1, 2, {}};
    const Scalar::State q{2, {1, -2, 3}};
    const t::Equations native{Scalar{}};
    const t::ConservativeTransport<R> varying{{2, 1, 1}};
    const t::Equations weighted{Scalar{}, varying};
    const t::Equations uniform{Scalar{}, t::ConservativeTransport<R>{{}}};
    const t::Equations corrected{Scalar{}, varying, Correction{4}};
    static_assert(native.form == t::Form::Kinematic && weighted.form == t::Form::Conservative);
    check(native.source(f, q)[0] == 6 && native.diffusivity(f, q)[0] == 5, "kinematic coefficients");
    check(uniform.source(f, q)[0] == 18 && uniform.diffusivity(f, q)[0] == 15, "constant density");
    check(weighted.source(f, q)[0] == 3 && weighted.source_jacobian(f, q)(0, 0) == -3, "product rule");
    check(corrected.source(f, q)[0] == 27 && corrected.diffusivity(f, q)[0] == 15, "native correction");
    const R h = R{1}/R{64};
    const R fd = (corrected.source(f, {q.q + h, q.grad})[0] - corrected.source(f, {q.q - h, q.grad})[0]) / (2*h);
    near(corrected.source_jacobian(f, q)(0, 0), fd, R{64}*Kokkos::epsilon_v<R>, "source derivative");
    const t::Equations pair{Pair{}, varying};
    const auto d = pair.diffusivity(f, {2, 1, {}, {}});
    check(d[0] == 7 && d[1] == 13, "conservative model keeps its own diffusion");
}

/// @brief A local viscosity contribution supplied by a closure.
struct Eddy {
    template<class Real>
    KOKKOS_INLINE_FUNCTION Real evaluate(const R& mu) const { return static_cast<Real>(mu); }
};

/// @brief Minimal context consumed by a face field.
struct Face {
    LocalIndex face; ///< Local face index.
};

/// @brief Samples the same flux law with single and composite providers on device.
void coefficients(const Exec& exec) {
    const auto base = p::TransportProperties{p::ConstantViscosity{R{2}}, p::ConstantConductivity{R{5}}};
    const auto extra = p::TransportProperties{Eddy{}, p::ConstantPrandtl{R{2}, p::ConstantHeatCapacity{R{6}}}};
    const p::Sum properties{base, extra};
    properties.validate();
    check(!properties(R{-1}).valid(), "negative contribution cannot cancel");
    const transport::SumCoefficient invalid{transport::UniformCoefficient<R>{2}, transport::UniformCoefficient<R>{-1}};
    check(invalid(Face{}) < 0, "negative diffusion contribution cannot cancel");
    const auto input = test::upload_values<StorageReal>(exec, "eddy", {0, 3});
    const transport::UniformCoefficient<R> mu{2};
    const transport::SumCoefficient sum{mu, transport::FaceCoefficient{input}};
    mesh::device::MeshView<> mesh{};
    mesh.sizes.n_faces = 2;
    transport::validate_face_coefficient<Exec>(mesh, sum);
    const transport::IsotropicDiffusion effective{sum};
    const transport::IsotropicDiffusion molecular{mu};
    Kokkos::View<R**, Space> result("flux", 2, 4);
    Kokkos::parallel_for("turbulence/coefficients", Kokkos::RangePolicy<Exec>(exec, 0, 2),
        KOKKOS_LAMBDA(const LocalIndex i) {
            const auto c = properties(static_cast<R>(input(i)));
            const v::VelocityGradient<R> g{0, 4, 0, 0, 0, 0, 0, 0, 0};
            const auto face = Face{i};
            result(i, 0) = effective.outward_flux(face, v::strain_magnitude(g));
            result(i, 1) = molecular.outward_flux(face, v::rotation_magnitude(g));
            result(i, 2) = v::NewtonianStress{}(g, c.dynamic_viscosity).value.xy;
            result(i, 3) = v::FourierHeatFlux{}.from_normal_gradient(R{2}, c.thermal_conductivity).value;
        });
    const auto h = test::host_snapshot(exec, result);
    check(h(0, 0) == h(0, 1) && h(0, 0) == -8 && h(0, 2) == 8 && h(0, 3) == -10, "wall limit");
    check(h(1, 0) == -20 && h(1, 1) == -8 && h(1, 2) == 20 && h(1, 3) == -28, "effective properties");
}

/// @brief Local source and derivative providers for the existing balance operator.
/// @tparam Derivative Selects the Jacobian instead of the source.
/// @tparam Fields Borrowed model fields in equation order.
template<bool Derivative, class Fields>
struct Provider {
    Fields data; ///< Borrowed fields.
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t i) const {
        const Flow flow{3, 1, 2, {}};
        const Pair::State state{data.template value<0>(i), data.template value<1>(i),
                                data.template gradient<0>(i), data.template gradient<1>(i)};
        const t::Equations eq{Pair{}, t::ConservativeTransport<R>{{2, 3, 4}}};
        if constexpr (Derivative) return eq.source_jacobian(flow, state);
        else return eq.source(flow, state);
    }
};

/// @brief One diagonal block per local cell.
struct Entries {
    Kokkos::View<std::size_t*, Space> diagonal; ///< Cell-to-block map.
};

/// @brief Passes source densities and their derivatives through real assembly kernels.
void assembly(const Exec& exec) {
    const auto volumes = test::upload_values<GeometryReal>(exec, "volumes", {2, 5});
    mesh::device::MeshView<> mesh{};
    mesh.sizes.n_own = mesh.sizes.n_cells = 2;
    mesh.active_mask = mesh::device::MeshData::CellGeometry;
    mesh.geometry.cell_volume = volumes;
    constexpr auto location = fields::FieldLocation::CellExtnd;
    fields::FieldStorage<StorageReal> x("x", 3, location, exec), y("y", 3, location, exec);
    fields::FieldStorage<StorageReal, 3, Exec, Kokkos::LayoutRight> dx("dx", 3, location, exec);
    fields::FieldStorage<StorageReal, 3> dy("dy", 3, location, exec);
    x.fill_async(exec, 2);
    y.fill_async(exec, 1);
    dx.fill_async(exec, 4);
    dy.fill_async(exec, 6);
    const t::VariableFields data{fields::pack(x.view(), y.view()), fields::pack(dx.view(), dy.view())};
    data.validate<Exec>(3);
    const Entries entries{test::upload_values<std::size_t>(exec, "diagonal", {1, 0})};
    Kokkos::View<R***, Space> blocks("blocks", 2, 2, 2);
    Kokkos::View<R*, Space> a("a", 3), b("b", 3);
    Kokkos::deep_copy(exec, blocks, R{7});
    Kokkos::deep_copy(exec, a, R{1});
    Kokkos::deep_copy(exec, b, R{2});
    transport::balance::SourceOperator<> op(mesh, exec);
    transport::balance::AssemblyStatus<> status(exec);
    status.begin_async();
    op.add_components_async(fields::pack(a, b), status, Provider<false, decltype(data)>{data});
    op.add_jacobian_async(transport::assembly::BlockView{blocks, entries}, status, Provider<true, decltype(data)>{data});
    (void)status.check();
    const auto ha = test::host_snapshot(exec, a);
    const auto hb = test::host_snapshot(exec, b);
    const auto hj = test::host_snapshot(exec, blocks);
    check(ha(0) == 3 && ha(1) == 6 && hb(0) == 32 && hb(1) == 77, "volume weighted source");
    check(ha(2) == 1 && hb(2) == 2, "unowned field slots untouched");
    check(hj(1, 0, 0) == 13 && hj(1, 0, 1) == 1 && hj(0, 1, 0) == -23 && hj(0, 1, 1) == 22,
          "mapped blocks contain minus volume times derivative");
}

/// @brief Captures a diagnostic locally for negative test cases.
struct Capture {
    t::Error* slot; ///< Location receiving the first error.
    KOKKOS_INLINE_FUNCTION void fail(t::Error error, const char*) const { *slot = error; }
};

/// @brief Checks model-specific admissibility and shared diagnostics on both paths.
void diagnostics_case(const Exec& exec) {
    const Flow f{3, 1, 2, {}};
    const Scalar::State q{-2, {1, -2, 3}};
    t::Error code = t::Error::Count;
    const Capture capture{&code};
    check(!t::check_inputs(Scalar{}, {0, 1, 2, {}}, q, capture) && code == t::Error::Flow, "density error");
    check(!t::check_inputs(Scalar{}, {1, 1, Kokkos::infinity_v<R>, {}}, q, capture) &&
          code == t::Error::State, "missing wall for a wall-dependent closure");
    check(!t::check_coefficient(R{-1}, t::Error::Viscosity, capture) && code == t::Error::Viscosity, "bad viscosity");
    check(!t::check_coefficient(Kokkos::quiet_NaN_v<R>, t::Error::Diffusivity, capture) &&
          code == t::Error::Diffusivity, "bad diffusion");
    using Group = t::DiagnosticGroup<Scalar>;
    diagnostics::Status<Exec, Group, t::DiagnosticGroup<Pair>> status(exec);
    status.begin_async();
    const auto flags = status.device_flags<Group>(exec);
    Kokkos::View<R*, Space> result("signed", 1);
    Kokkos::parallel_for("turbulence/diagnostics", Kokkos::RangePolicy<Exec>(exec, 0, 1),
        KOKKOS_LAMBDA(const LocalIndex i) {
            bool failed = false;
            const diagnostics::DeviceErrors errors(flags, failed);
            if (!t::check_inputs(Scalar{}, f, q, errors)) return;
            const R mu = Scalar{}.eddy_viscosity(f, q);
            if (!t::check_coefficient(mu, t::Error::Viscosity, errors)) return;
            const t::Equations eq{Scalar{}, t::ConservativeTransport<R>{{2, 1, 1}}};
            result(i) = eq.source(f, q)[0] + eq.source_jacobian(f, q)(0, 0) + mu;
        });
    (void)status.check();
    check(test::host_snapshot(exec, result)(0) == -12, "negative scalar allowed with zero eddy viscosity");
}

/// @brief Verifies propagation from a failed local evaluation to the model's host diagnostic.
void reject_state(const Exec& exec) {
    diagnostics::Status<Exec, t::DiagnosticGroup<Scalar>> status(exec);
    status.begin_async();
    const auto flags = status.device_flags(exec);
    Kokkos::parallel_for("turbulence/reject_state", Kokkos::RangePolicy<Exec>(exec, 0, 1),
        KOKKOS_LAMBDA(const LocalIndex) {
            bool failed = false;
            const diagnostics::DeviceErrors errors(flags, failed);
            t::check_inputs(Scalar{}, Flow{1, 1, 0, {}}, Scalar::State{}, errors);
        });
    (void)status.check();
    check(false, "missing scalar error");
}

} // namespace turbulence_tests

/// @brief Runs the turbulence infrastructure tests.
int main(int argc, char** argv) {
    using namespace turbulence_tests;
    const std::array cases{
        test::Case{"kinematics", kinematics}, test::Case{"formulation", formulation},
        test::Case{"coefficients", coefficients}, test::Case{"assembly", assembly},
        test::Case{"diagnostics", diagnostics_case}};
    if (argc == 2 && std::string_view(argv[1]) == "reject_state") {
        const std::array rejection{test::Case{"reject_state", reject_state}};
        return test::run(argc, argv, "transport.turbulence", rejection);
    }
    return test::run(argc, argv, "transport.turbulence", cases);
}
