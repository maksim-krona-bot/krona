#pragma once

#include <krona/numerics/time/scheme.hpp>
#include <krona/transport/euler/status.hpp>
#include <array>
#include <optional>

namespace krona::solvers::compressible {

/// @brief Local wall-clock times in seconds. Timings are zero when disabled.
struct IterationTimings {
    double prepare_fields = 0;   ///< Primitive halo, boundary samples, derivatives, limiter factors and their exchange.
    double residual = 0;         ///< Fluxes, physical time term, RHS conversion and residual norms.
    double jacobian = 0;         ///< Assembly, pseudo-time diagonal, status checks and matrix commit.
    double linear_solve = 0;     ///< Linear upload, setup, iteration, solution transfer and residual verification.
    double update_state = 0;     ///< Conservative update and conversion to primitive variables.
    double total = 0;            ///< Complete evaluation and optional update, excluding the callback.
};

/// @brief Reports the residual of the input state and the work done to update it.
struct IterationResult {
    double residual_norm = 0;                        ///< Global Euclidean norm before the update.
    std::optional<int> linear_iterations;            ///< Krylov iterations when a state update was performed.
    transport::euler::AssemblyReport euler;          ///< Local reconstruction and Riemann fallback counts.
    std::array<double, 5> equation_residual_norms{}; ///< Global L2 norms for mass, x/y/z momentum and energy.
    IterationTimings timings;                        ///< Local timings for this evaluation and possible update.
    std::optional<double> linear_residual_norm;      ///< Global true residual when available for the linear update.
};

/// @brief Reports why the pseudo-time iteration stopped and the residual at the returned state.
struct SolveResult {
    int updates = 0;              ///< Number of pseudo-time corrections applied.
    bool converged = false;       ///< Whether the final norm met the configured tolerance.
    double initial_residual = 0;  ///< Global residual norm at the starting state.
    double final_residual = 0;    ///< Global residual norm at the returned state.
};

/// @brief Describes an accepted physical step, including one accepted at the update limit.
struct StepResult {
    double time = 0;                                   ///< Absolute physical time of the returned state.
    numerics::time::Scheme scheme 
            = numerics::time::Scheme::BackwardEuler;   ///< Scheme actually used, including startup.
    SolveResult solve;                                 ///< Convergence and residuals of the inner pseudo-time solve.
};

} // namespace krona::solvers::compressible
