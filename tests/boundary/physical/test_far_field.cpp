#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/boundary/physical/evaluate.hpp>
#include <krona/numerics/riemann/hllc.hpp>
#include <krona/transport/euler/boundary_jacobian.hpp>
#include <krona/transport/properties/properties.hpp>
#include <krona/transport/viscous/boundary_jacobian.hpp>

namespace {

using namespace krona::test;
namespace ph = krona::boundary::physical;
namespace eu = krona::transport::euler;
namespace vr = krona::transport::viscous;
namespace tp = krona::transport::properties;

using Real = krona::ComputeReal;
using Space = Exec::memory_space;
using Gas = krona::thermodynamics::IdealGas<Real>;
using State = krona::flow::Primitive<Real, true>;
using Model = ph::Compressible<Gas, ph::PerfectGasCharacteristics>;

/// @brief Verifies far-field Riemann invariants across supersonic/subsonic inflow and outflow regimes.
/// @param exec Execution-space instance running the evaluation kernel.
void characteristics(const Exec& exec) {
    Kokkos::View<State*[2], Space> states("far field", 5);
    const Model model{Gas{}, {}};
    Kokkos::parallel_for("test/far_field", Kokkos::RangePolicy<Exec>(exec, 0, 5), KOKKOS_LAMBDA(int i) {
        krona::boundary::FaceContext<Real> context;
        context.nx = 1;
        ph::FarField<Real> ambient{96000, 320, {20, 50, 60}};
        State inside{100000, {120, 30, 40}, 300};
        if (i == 0) {
            ambient = {5585, 107, {}, 3, {0, 1, 0}};
            inside = {ambient.pressure, {0, Real{3} * model.eos.from_pT(ambient.pressure,
                       ambient.temperature).sound_speed, 0}, ambient.temperature};
        } else if (i == 2) {
            inside.velocity.x = -120;
            ambient.velocity.x = -20;
        } else if (i == 3) {
            inside.velocity.x = 700;
        } else if (i == 4) {
            inside.velocity.x = -700;
            ambient.velocity.x = -800;
        }
        states(i, 0) = ph::evaluate_face(ambient, context, inside, model);
        states(i, 1) = ph::evaluate_exterior(ambient, context, inside, model);
    });
    const auto host = host_snapshot(exec, states);
    const Real tolerance = Real{64} * Kokkos::epsilon_v<Real>;
    const auto close = [tolerance](Real actual, Real expected, const char* message) {
        near(actual, expected, tolerance * Kokkos::max(Real{1}, Kokkos::abs(expected)), message);
    };
    const auto compare = [&](State actual, State expected) {
        close(actual.pressure, expected.pressure, "Far-field pressure");
        close(actual.temperature, expected.temperature, "Far-field temperature");
        for (std::size_t k = 0; k < 3; ++k)
            close(actual.velocity[k], expected.velocity[k], "Far-field velocity component");
    };

    const Real a_free = model.eos.from_pT(Real{5585}, Real{107}).sound_speed;
    compare(host(0, 0), {5585, {0, Real{3} * a_free, 0}, 107});
    compare(host(3, 0), {100000, {700, 30, 40}, 300});
    compare(host(4, 0), {96000, {-800, 50, 60}, 320});
    for (int i : {1, 2}) {
        const Real sign = i == 1 ? Real{1} : Real{-1};
        const auto q = model.thermodynamic(host(i, 0));
        const auto inside = model.eos.from_pT(Real{100000}, Real{300});
        const auto outside = model.eos.from_pT(Real{96000}, Real{320});
        const Real scale = Real{2} / (model.eos.gamma - Real{1});
        const Real un = host(i, 0).velocity.x;
        check(sign * un > Real{0}, "Far-field subsonic flow direction");
        close(un + scale * q.sound_speed, sign * Real{120} + scale * inside.sound_speed,
              "Far-field outgoing invariant");
        close(un - scale * q.sound_speed, sign * Real{20} - scale * outside.sound_speed,
              "Far-field incoming invariant");
        close(q.entropy, i == 1 ? inside.entropy : outside.entropy, "Far-field upwind entropy");
        close(host(i, 0).velocity.y, i == 1 ? Real{30} : Real{50}, "Far-field upwind tangential velocity");
    }
    for (int i = 0; i < 5; ++i)
        compare(host(i, 1), host(i, 0));
}

/// @brief Verifies viscous far-field faces zero normal gradients while keeping tangential gradients.
/// @param exec Execution-space instance running the evaluation kernel.
void viscous(const Exec& exec) {
    Kokkos::View<Real*, Space> results("far-field diffusion", 4);
    const Model model{Gas{}, {}};
    const tp::TransportProperties properties{tp::ConstantViscosity{Real{1}}, tp::ConstantConductivity{Real{2}}};
    Kokkos::parallel_for("test/far_field_viscous", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        krona::boundary::FaceContext<Real> context;
        context.nx = 1;
        context.distance = 1;
        const State inside{100000, {0, 120, 0}, 300};
        const ph::FarField<Real> ambient{105000, 310, {0, 150, 0}};
        const vr::detail::Gradients<Real> gradients{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}};
        vr::detail::BoundaryFace<Real> face;
        const bool prepared = vr::detail::prepare_boundary(context, ambient, model, inside, gradients,
                                                            properties, Real{0}, face);
        results(0) = Real(prepared);
        if (!prepared) return;
        results(1) = face.data.gradients.u.x + face.data.gradients.v.x +
                     face.data.gradients.w.x + face.data.gradients.temperature.x;
        results(2) = face.data.gradients.u.y + face.data.gradients.v.y +
                     face.data.gradients.w.y + face.data.gradients.temperature.y;
        const vr::BoundaryLinearizationInput<Real> input{context, inside, gradients, face};
        results(3) = Real(vr::WallLinearization{}(input, ambient, model, properties).valid);
    });
    const auto host = host_snapshot(exec, results);
    check(host(0) == 1 && host(3) == 1, "Far-field viscous trace and Jacobian are valid");
    check(host(1) == 0, "Far-field normal gradients vanish");
    check(host(2) == 26, "Far-field tangential gradients are retained");
}

/// @brief Verifies inviscid far-field Euler finite-difference Jacobians are valid at normal Mach -1, 0, and 1.
/// @param exec Execution-space instance running the evaluation kernel.
void inviscid(const Exec& exec) {
    Kokkos::View<int*, Space> valid("far-field Euler Jacobian", 3);
    const Model model{Gas{}, {}};
    Kokkos::parallel_for("test/far_field_euler", Kokkos::RangePolicy<Exec>(exec, 0, 3), KOKKOS_LAMBDA(int i) {
        krona::boundary::FaceContext<Real> context;
        context.nx = 1;
        const Real a = model.eos.from_pT(Real{5585}, Real{107}).sound_speed;
        const State inside{5585, {Real(i - 1) * a, Real{3} * a, 0}, 107};
        const auto ambient = ph::far_field<Real>(inside.pressure, inside.temperature, inside.velocity);
        const eu::Thermodynamics state_law{model.eos};
        const eu::BoundaryLinearizationState<Real> states{state_law(inside), inside, {}};
        valid(i) = eu::FiniteDifferenceBoundary{}(context, ambient, model, eu::EvaluatedExterior<>{},
            states, state_law, krona::numerics::riemann::Hllc<>{}).valid;
    });
    const auto host = host_snapshot(exec, valid);
    for (int i = 0; i < 3; ++i)
        check(host(i) == 1, "Far-field Euler Jacobian is valid at normal Mach -1, 0 and 1");
}

} // namespace

/// @brief Runs the selected far-field boundary case through the shared test harness.
int main(int argc, char** argv) {
    const std::array cases{
        Case{"characteristics", characteristics},
        Case{"inviscid", inviscid},
        Case{"viscous", viscous},
    };
    return krona::test::run(argc, argv, "physical_far_field", cases);
}
