#include <krona/transport/turbulence/models/spalart_allmaras/negative.hpp>
#include <krona/transport/turbulence/diagnostics.hpp>
#include <krona/transport/turbulence/equations.hpp>
#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <array>
#include <cmath>
#include <limits>

namespace sa_tests {

namespace t = krona::transport::turbulence;
using krona::test::Exec;
using krona::test::check;
using krona::test::near;
using R = krona::ComputeReal;
using Model = t::SpalartAllmarasNegative<R>;
using State = Model::State;
using Flow = Model::Flow;
using Vector = krona::math::Vector3<R>;

static_assert(t::Model<Model>);
static_assert(Model::equations == 1 && Model::form == t::Form::Kinematic);

/// @brief Sets du/dy to the desired vorticity magnitude.
/// @param omega Shear rate.
/// @return A flow with nu = 1/2 and wall distance 2.
KOKKOS_INLINE_FUNCTION Flow shear(R omega = 3) {
    Flow flow{2, 1, 2, {}};
    flow.velocity_gradient.du_dy = omega;
    return flow;
}

/// @brief Uses a fixed gradient so only the working variable changes.
/// @param q Value of nu_tilde.
/// @return The state used for the reference values below.
KOKKOS_INLINE_FUNCTION State point(R q) { return {q, {R{0.25}, R{-0.5}, 1}}; }

/// @brief Compares against values calculated from the published equations at 70 decimal digits.
/// @param actual Model output.
/// @param expected Reference rounded to the precision of a test literal.
/// @param name Quantity being checked.
void reference(R actual, double expected, std::string_view name) {
    const R value = static_cast<R>(expected);
    const R tolerance = R{64} * Kokkos::epsilon_v<R> * Kokkos::max(R{1}, Kokkos::abs(value));
    near(actual, value, tolerance, name);
}

/// @brief Checks the trip factor and the signed wall term on the standard SA branch.
void positive(const Exec&) {
    const Model m;
    const auto f = shear();
    const auto q = point(R{0.25});
    const auto terms = m.source_terms(f, q);
    reference(terms.production, -0.006367085590773427, "production with ft2 above one");
    reference(terms.wall, 0.009192709590633021, "signed wall term");
    reference(terms.gradient, 1.2245625, "gradient source");
    reference(terms.derivative, 0.1324441674050695, "local derivative");
    reference(m.diffusivity(f, q)[0], 1.125, "diffusion uses q");
    reference(m.eddy_viscosity(f, point(R{1.5})), 0.2104382571555502, "eddy viscosity at chi = 3");
    reference(m.source(f, point(5))[0], -38.32128040968823, "source at chi = 10");
    reference(m.source_jacobian(f, point(5))(0, 0), -15.53020822065795, "slope at chi = 10");

    // A direct cube of chi would overflow even though the answer is small.
    auto thin = shear(0);
    thin.dynamic_viscosity = R{2} * Kokkos::sqrt(std::numeric_limits<R>::min());
    reference(m.eddy_viscosity(thin, point(2)), 4, "large positive ratio");
    check(Kokkos::isfinite(m.source_jacobian(thin, point(2))(0, 0)), "large ratio slope");
}

/// @brief Checks both signs of fn, including a case where diffusion nearly vanishes.
void negative(const Exec&) {
    const Model m;
    const auto f = shear();
    const auto q = point(-2);
    const auto terms = m.source_terms(f, q);
    check(m.eddy_viscosity(f, q) == 0, "negative q gives zero eddy viscosity");
    reference(terms.production, 0.1626, "negative branch production");
    reference(terms.wall, 3.239067816775729, "wall term restores negative q");
    reference(terms.gradient, 1.2245625, "gradient term remains active");
    reference(terms.total(), 4.626230316775729, "signed source");
    reference(terms.derivative, -3.320367816775729, "negative branch slope");
    reference(m.diffusivity(f, q)[0], 2.55, "negative fn");
    reference(m.diffusivity_jacobian(f, q)(0, 0), -2.34, "negative fn derivative");
    const auto low = point(-R{7}/R{10});
    reference(m.diffusivity(f, low)[0], 0.007426376440460948, "positive fn");
    reference(m.diffusivity_jacobian(f, low)(0, 0), -0.06384260633056868, "positive fn derivative");
    auto thin = f;
    thin.dynamic_viscosity = std::numeric_limits<R>::min();
    reference(m.diffusivity(thin, q)[0], 3, "large negative ratio");
}

/// @brief Checks what remains when the signed variable crosses zero.
void zero(const Exec&) {
    const Model m;
    const auto q = point(0);
    const auto f = shear();
    check(m.eddy_viscosity(f, q) == 0, "zero q");
    reference(m.diffusivity(f, q)[0], 0.75, "molecular diffusion");
    reference(m.diffusivity_jacobian(f, q)(0, 0), 1.5, "diffusion slope at zero");
    reference(m.source(f, q)[0], 1.2245625, "gradient survives at zero");
    reference(m.source_jacobian(f, q)(0, 0), -0.0813, "common derivative at zero");
    check(m.source(shear(0), State{})[0] == 0 && m.source_jacobian(shear(0), State{})(0, 0) == 0,
          "still fluid with uniform zero q");
}

/// @brief Exercises the smooth rotation limit, the cap on r and zero vorticity.
void rotation(const Exec&) {
    const Model m;
    const auto q = point(R{1.5});
    reference(m.source_terms(shear(3), q).production, 0.1003119979498563, "smooth rotation branch");
    reference(m.source(shear(1), q)[0], -2.399851863411028, "capped r");
    reference(m.source_jacobian(shear(1), q)(0, 0), -4.885782205707593, "constant r at the cap");
    reference(m.source(shear(0), q)[0], -2.422772695420214, "zero modified rotation");
    reference(m.source_jacobian(shear(0), q)(0, 0), -4.899379742467526, "zero rotation derivative");
    auto expansion = shear(0);
    expansion.velocity_gradient.du_dx = expansion.velocity_gradient.dv_dy = 4;
    check(m.source(expansion, q)[0] == m.source(shear(0), q)[0], "strain alone is not rotation");
}

/// @brief Checks local derivatives by perturbing only q, keeping both gradients fixed.
/// @tparam Equations Native or density-weighted SA equation.
/// @param eq Equation to test.
/// @param f Local flow data.
/// @param q Working variable away from a branch switch.
template<class Equations>
void differences(const Equations& eq, const Flow& f, R q) {
    const R step = std::cbrt(Kokkos::epsilon_v<R>);
    const R h = step * Kokkos::max(R{1}, Kokkos::abs(q));
    const auto plus = point(q + h);
    const auto minus = point(q - h);
    const R ds = (eq.source(f, plus)[0] - eq.source(f, minus)[0]) / (2*h);
    const R dd = (eq.diffusivity(f, plus)[0] - eq.diffusivity(f, minus)[0]) / (2*h);
    const R tol = R{64} * step * step;
    near(eq.source_jacobian(f, point(q))(0, 0), ds, tol * Kokkos::max(R{1}, Kokkos::abs(ds)), "source slope");
    const R weight = eq.form == t::Form::Conservative ? f.density : R{1};
    const R slope = eq.model.diffusivity_jacobian(f, point(q))(0, 0);
    near(weight * slope, dd, tol * Kokkos::max(R{1}, Kokkos::abs(dd)), "diffusion slope");
}

/// @brief Tests the derivative on both rotation branches and both sides of zero.
void jacobian(const Exec&) {
    const t::Equations eq{Model{}};
    for (R q : {R{-2}, R{-0.5}, R{0.25}, R{0.75}, R{1.5}, R{5}, R{8}})
        differences(eq, shear(), q);
    differences(eq, shear(0), R{1.5});
    differences(eq, shear(1), R{1.5});
}

/// @brief Checks the density gradient term with the real SA diffusion law.
void conservative(const Exec&) {
    const auto f = shear();
    const t::Equations eq{Model{}, t::ConservativeTransport<R>{{2, 1, 3}}};
    const auto q = point(-2);
    reference(eq.diffusivity(f, q)[0], 5.1, "rho D");
    reference(eq.source(f, q)[0], 2*4.626230316775729 - 3*2.55, "density gradient source");
    reference(eq.source_jacobian(f, q)(0, 0), -2*3.320367816775729 + 3*2.34, "density gradient slope");
    differences(eq, f, R{-2});
    differences(eq, f, R{1.5});
}

/// @brief Rejects unusable wall distances and nonfinite inputs while accepting a signed q.
void inputs(const Exec&) {
    const Model m;
    auto f = shear();
    auto q = point(-1);
    check(m.admissible(f, q), "negative q is allowed");
    f.wall_distance = Kokkos::infinity_v<R>;
    check(!m.admissible(f, q), "no wall was selected");
    f.wall_distance = 0;
    check(!m.admissible(f, q), "a wall face is not a source cell");
    f = shear();
    f.dynamic_viscosity = 0;
    check(!m.admissible(f, q), "SA needs positive viscosity");
    q.grad_nu_tilde.y = Kokkos::quiet_NaN_v<R>;
    check(!m.admissible(shear(), q), "invalid gradient");
    check(!m.admissible(shear(), point(Kokkos::infinity_v<R>)), "invalid working variable");
}

/// @brief Runs both branches with the project's execution space and diagnostic batch.
/// @param exec Execution space shared by the kernel and the host copy.
void device(const Exec& exec) {
    using Group = t::DiagnosticGroup<Model>;
    krona::diagnostics::Status<Exec, Group> status(exec);
    const auto input = krona::test::upload_values<krona::StorageReal>(exec, "q", {-2, 0, 1.5});
    Kokkos::View<R**, Exec::memory_space> out("sa_neg", 3, 4);
    status.begin_async();
    const auto flags = status.device_flags(exec);
    Kokkos::parallel_for("sa_neg/check", krona::test::Policy(exec, 0, 3),
        KOKKOS_LAMBDA(const krona::LocalIndex i) {
            bool failed = false;
            const krona::diagnostics::DeviceErrors errors(flags, failed);
            const Model model;
            const auto state = point(static_cast<R>(input(i)));
            const auto f = shear();
            if (!t::check_inputs(model, f, state, errors)) return;
            const R mu = model.eddy_viscosity(f, state);
            const R d = model.diffusivity(f, state)[0];
            if (!t::check_coefficient(mu, t::Error::Viscosity, errors) ||
                !t::check_coefficient(d, t::Error::Diffusivity, errors)) return;
            out(i, 0) = mu;
            out(i, 1) = d;
            out(i, 2) = model.source(f, state)[0];
            out(i, 3) = model.source_jacobian(f, state)(0, 0);
        });
    (void)status.check();
    const auto h = krona::test::host_snapshot(exec, out);
    reference(h(0, 1), 2.55, "negative diffusion on device");
    reference(h(0, 2), 4.626230316775729, "negative source on device");
    reference(h(1, 3), -0.0813, "derivative at zero on device");
    reference(h(2, 0), 0.2104382571555502, "eddy viscosity on device");
    reference(h(2, 2), -2.322460697470357, "positive source on device");
    reference(h(2, 3), -4.901547980639392, "positive derivative on device");
}

} // namespace sa_tests

/// @brief Runs all SA-neg checks or just the case named on the command line.
/// @param argc,argv Arguments passed to the test runner.
/// @return Exit status from the test runner.
int main(int argc, char** argv) {
    using namespace sa_tests;
    using krona::test::Case;
    const std::array cases{
        Case{"positive", positive}, Case{"negative", negative}, Case{"zero", zero}, Case{"rotation", rotation},
        Case{"jacobian", jacobian}, Case{"conservative", conservative}, Case{"inputs", inputs}, Case{"device", device}};
    return krona::test::run(argc, argv, "transport.turbulence.sa_neg", cases);
}
