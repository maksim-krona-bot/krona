#pragma once

#include <limits>

namespace krona::linalg {

/// @brief Outcome and residual metrics returned by `Solver::solve()` and `Solver::solve_from_zero()`.
struct SolveResult {
    bool converged = false;                                         ///< Final pass/fail under the chosen verification policy.
    bool residual_checked = false;                                  ///< True when `residual_norm` and `relative_residual` hold a true `b - A*x` measurement.
    bool krylov_converged = false;                                  ///< Convergence status reported by the backend solver (meaningful when `iterations_started` is true).
    bool iterations_started = false;                                ///< False on early exit (accepted initial guess, empty system, or `maximum_iterations == 0`).
    int iterations = 0;                                             ///< Iteration count reported by the backend (`0` on early exit).
    double residual_norm = std::numeric_limits<double>::quiet_NaN();     ///< True `||b - A*x||_2` when `residual_checked` is true; `NaN` otherwise.
    double initial_residual_norm = 0;                               ///< Initial `||b - A*x_0||_2` (`||b||_2` for `solve_from_zero()`).
    double rhs_norm = 0;                                            ///< Global `||b||_2`.
    double relative_residual = std::numeric_limits<double>::quiet_NaN(); ///< `residual_norm / reference` when `residual_checked` is true; `NaN` otherwise.
    double residual_threshold = 0;                                  ///< Stopping threshold `max(absolute_tolerance, relative_tolerance * reference)`.
};

} // namespace krona::linalg
