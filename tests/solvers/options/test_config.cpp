#include <harness/host_runner.hpp>
#include <krona/transport/compressible/config.hpp>
#include <krona/transport/incompressible/config.hpp>
#include <krona/transport/scalar/config.hpp>

#include <array>

namespace {
using namespace krona;
using test::host::check;
using numerics::time::Scheme;

/// @brief Checks that omitted linear settings preserve the C++ options.
/// @param actual Parsed settings.
/// @param expected Settings from the owning solver.
void check_linear(const linalg::SolverOptions& actual, const linalg::SolverOptions& expected) {
    check(actual.method == expected.method && actual.preconditioner == expected.preconditioner, "method");
    check(actual.maximum_iterations == expected.maximum_iterations && actual.restart_length == expected.restart_length,
          "iteration limits");
    check(actual.relative_tolerance == expected.relative_tolerance &&
          actual.absolute_tolerance == expected.absolute_tolerance, "tolerances");
    check(actual.side == expected.side && actual.verify_residual == expected.verify_residual, "linear policy");
}

/// @brief Reads minimal inputs for each application.
void defaults(mpi::CommView) {
    const auto scalar = transport::scalar::parse_config("[scalars.phi]", "phi");
    const auto gas = transport::compressible::parse_config("[flow.initial]\npressure=1\ntemperature=300");
    const auto flow = transport::incompressible::parse_config("[flow]");
    check_linear(scalar.solver.linear, solvers::scalar::Options{}.linear);
    check_linear(gas.solver.linear, solvers::compressible::Options{}.linear);
    check_linear(flow.solver.momentum_linear, solvers::incompressible::Options{}.momentum_linear);
    check_linear(flow.solver.pressure_linear, solvers::incompressible::Options{}.pressure_linear);
    check(scalar.solver.time_scheme == Scheme::BackwardEuler && !gas.solver.time &&
          flow.solver.time_scheme == Scheme::Steady, "default time schemes");
}

/// @brief Checks that explicit input survives parsing, including a zero relative tolerance.
void overrides(mpi::CommView) {
    const auto gas = transport::compressible::parse_config(R"(
[flow.initial]
snapshot="initial.h5"
[flow.time]
scheme="bdf2"
dt=0.125
steps=4
[flow.transport]
enabled=true
bulk_viscosity=0.5
[flow.linear_solver]
method="GMRES"
preconditioner="NONE"
relative_tolerance=0
absolute_tolerance=0.25
maximum_iterations=100
restart_length=30
[flow.linear_solver.trilinos]
orthogonalization="IMGS"
)");
    const auto& linear = gas.solver.linear;
    check(linear.method == "GMRES" && linear.preconditioner == "NONE", "explicit solver");
    check(linear.maximum_iterations == 100 && linear.restart_length == 30, "explicit limits");
    check(linear.relative_tolerance == 0 && linear.absolute_tolerance == 0.25, "absolute-only convergence");
    check(linear.trilinos.orthogonalization == "IMGS", "Trilinos override");
    check(gas.solver.time && gas.solver.time->scheme == Scheme::Bdf2 &&
          gas.solver.time->dt == 0.125 && gas.steps == 4, "physical time");
    check(gas.solver.viscous_enabled && gas.solver.bulk_viscosity == 0.5, "viscous stress");
}

/// @brief Checks shared geometry and independent solver controls of coupled equations.
void coupled(mpi::CommView) {
    const auto config = transport::incompressible::parse_config(R"(
[flow.time]
scheme="backward_euler"
dt=0.25
[flow.initial]
nu_tilde=0
[flow.numerics.gradient]
method="green_gauss_cell"
[flow.numerics.diffusion]
nonorthogonal_correction=true
[flow.thermal]
heat_capacity=2
conductivity=1
[flow.turbulence]
model="sa_neg"
[flow.linear_solver.temperature]
restart_length=13
)");
    check(config.thermal && config.turbulence, "optional equations");
    const auto& temperature = config.thermal->solver.scalar;
    const auto& sa = config.turbulence->solver.scalar;
    for (const auto* equation : {&temperature, &sa}) {
        check(equation->time_scheme == Scheme::BackwardEuler && equation->time_step == 0.25, "flow time");
        check(equation->gradient.scheme == numerics::gradient::Scheme::GreenGaussCell, "gradient");
        check(equation->nonorthogonal_correction && !equation->diffusion_geometry.require_orthogonal, "geometry");
    }
    check(temperature.linear.restart_length == 13 && temperature.field_tag == 101 && sa.field_tag == 111,
          "per-equation controls");
    check_linear(sa.linear, solvers::turbulence::Options{}.scalar.linear);
}

/// @brief Rejects two explicit zero tolerances.
void zero_tolerances(mpi::CommView) {
    (void)transport::scalar::parse_config("[scalars.phi.linear_solver]\nrelative_tolerance=0", "phi");
}

/// @brief Rejects a limiter unsupported by the compressible solver.
void unsupported_limiter(mpi::CommView) {
    (void)transport::compressible::parse_config("[flow.initial]\nsnapshot='saved.h5'\n"
        "[flow.numerics.reconstruction]\nmethod='linear'\ncell_limiter='venkatakrishnan'");
}

/// @brief Rejects a misspelled scheme even when a typed fallback exists.
void unknown_scheme(mpi::CommView) {
    (void)transport::incompressible::parse_config("[flow.time]\nscheme='unknown'");
}
} // namespace

/// @brief Runs the configuration suite.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using krona::test::host::Case;
    const std::array cases{Case{"defaults", defaults}, Case{"overrides", overrides}, Case{"coupled", coupled},
                           Case{"zero_tolerances", zero_tolerances}, Case{"unsupported_limiter", unsupported_limiter},
                           Case{"unknown_scheme", unknown_scheme}};
    return krona::test::host::run(argc, argv, "solvers.options.config", cases);
}
