#include <krona/solvers/compressible/options.hpp>
#include <krona/solvers/incompressible/options.hpp>
#include <krona/solvers/incompressible/thermal_options.hpp>
#include <krona/solvers/scalar/options.hpp>
#include <krona/solvers/turbulence/options.hpp>
#include <harness/host_runner.hpp>

#include <array>
#include <concepts>

namespace {
using namespace krona;
using test::host::check;

/// @brief Checks the public defaults without constructing a solver or reading TOML.
/// @param comm Test communicator.
void defaults(mpi::CommView comm) {
    (void)comm;
    using numerics::time::Scheme;
    const solvers::scalar::Options scalar;
    const solvers::compressible::Options gas;
    const solvers::incompressible::Options flow;
    const solvers::incompressible::ThermalOptions thermal;
    const solvers::turbulence::Options turbulence;
    static_assert(std::same_as<decltype(gas.reconstruction), decltype(scalar.reconstruction)>);
    static_assert(std::same_as<decltype(flow.reconstruction), decltype(scalar.reconstruction)>);
    check(!gas.time && flow.time_scheme == Scheme::Steady && scalar.time_scheme == Scheme::BackwardEuler,
          "default physical time integration");
    check(!scalar.reconstructs() && !flow.reconstructs() && !gas.reconstruction.reconstructs(), "first order");
    for (const auto* linear : {&scalar.linear, &gas.linear, &flow.momentum_linear,
                               &thermal.scalar.linear, &turbulence.scalar.linear}) {
        check(linear->method == "FGMRES" && linear->preconditioner == "RELAXATION", "linear method");
        check(linear->maximum_iterations == 500 && linear->restart_length == 50, "Krylov limits");
        check(!linear->relative_tolerance && linear->absolute_tolerance == 0, "implicit relative tolerance");
        check(!linear->verify_residual && linear->side == linalg::PreconditioningSide::Automatic, "linear policy");
    }
    check(flow.pressure_linear.method == "CG" && flow.pressure_linear.preconditioner == "AMG", "pressure");
    linalg::SolverOptions options;
    check(options.effective_relative_tolerance<float>() == 1e-5, "single precision");
    check(options.effective_relative_tolerance<double>() == 1e-10, "double precision");
    options.relative_tolerance = 0;
    check(options.effective_relative_tolerance<float>() == 0, "explicit zero takes precedence");
}
} // namespace

/// @brief Runs the host-only options suite.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    const std::array cases{krona::test::host::Case{"defaults", defaults}};
    return krona::test::host::run(argc, argv, "solvers.options", cases);
}
