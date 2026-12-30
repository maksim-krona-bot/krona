#pragma once

#include <krona/config.hpp>
#include <vector>

namespace krona::solvers::scalar {

/// @brief What happened in one nonlinear update.
/// @tparam Real Type used for physical time.
template<class Real>
struct IterationResult {
    Real time;                          ///< Time used for the current trial.
    AccumulationReal residual;          ///< Global L2 norm of the balance before the update.
    LocalIndex linear_iterations;       ///< Iterations spent solving for the increment.
};

/// @brief Result of one steady solve or accepted transient step.
/// @tparam Real Type of the physical time reported by the solver.
template<class Real>
struct StepResult {
    Real time = 0;                      ///< Physical time at which the coefficients were evaluated.
    std::vector<int> linear_iterations; ///< Linear iteration count for each outer update.
};

} // namespace krona::solvers::scalar
