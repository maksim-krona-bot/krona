#pragma once

#include <krona/numerics/time/scheme.hpp>
#include <array>
#include <vector>

namespace krona::solvers::incompressible {

/// @brief Convergence and conservation diagnostics recorded for one SIMPLE outer iteration.
struct IterationRecord {
    int iteration = 0;                                   ///< Zero-based SIMPLE iteration index within the solve or step.
    std::array<double, 3> momentum_residual{};           ///< Global L2 norms of delta-form momentum residuals `(r_x, r_y, r_z)`.
    double total_momentum_residual = 0.0;                ///< Euclidean norm combining all three momentum component residuals.
    double momentum_relative_residual = 0.0;             ///< `total_momentum_residual` normalized by the solve's reference norm.
    double continuity_residual = 0.0;                    ///< Global L2 norm of pre-correction `-\sum_f m_f^*`.
    double continuity_relative_residual = 0.0;           ///< `continuity_residual` normalized by the solve's reference norm.
    double post_correction_continuity_residual = 0.0;    ///< Global L2 norm of post-correction `-\sum_f m_f`.
    double boundary_mass_imbalance = 0.0;                ///< Global net outward boundary mass flux `\sum_{f\in\partial\Omega} m_f`.
    std::array<int, 3> momentum_linear_iterations{};     ///< Krylov iterations for each velocity component solve.
    int pressure_linear_iterations = 0;                  ///< Sum of Krylov iterations across all Poisson passes in this iteration.
    bool pressure_anchored = false;                      ///< True when at least one rank had a Dirichlet `PressureOutlet` anchor.
    double pressure_compatibility_imbalance = 0.0;       ///< Pre-pinning global RHS sum when unanchored (`0` when anchored).
};

/// @brief Summary returned by one steady SIMPLE solve (or the outer loop of one transient step).
struct SolveResult {
    bool converged = false;                ///< True when both momentum and continuity met the stopping tolerances.
    int iterations = 0;                    ///< Number of SIMPLE iterations performed.
    bool pressure_anchored = false;        ///< Anchor status observed in the last SIMPLE iteration.
    std::vector<IterationRecord> history;  ///< Per-iteration convergence and mass-balance records.
};

/// @brief Result of one accepted transient incompressible step.
/// @tparam Real Floating-point type used for physical time.
template<class Real>
struct StepResult {
    Real time = Real{0};                                                    ///< Accepted physical time of the updated fields.
    numerics::time::Scheme scheme = numerics::time::Scheme::BackwardEuler;  ///< Scheme actually used (startup uses `BackwardEuler`).
    SolveResult solve;                                                      ///< SIMPLE outer-iteration summary for this step.
};

} // namespace krona::solvers::incompressible
