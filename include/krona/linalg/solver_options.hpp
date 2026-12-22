#pragma once

#include <optional>
#include <string>

namespace krona::linalg {

/// @brief Side on which the preconditioner `M` is applied during iteration.
enum class PreconditioningSide {
    Automatic, ///< Backend chooses (left for symmetric solvers like CG/MINRES, right otherwise).
    Left,      ///< Left preconditioning (`M^-1 A`).
    Right      ///< Right preconditioning (`A M^-1`).
};

/// @brief Backend-independent solver selection and stopping controls.
/// @details `method` and `preconditioner` names are case-insensitive and interpreted by the active
///          backend (Trilinos or AmgX). All participating ranks must pass matching options.
struct SolverOptions {
    std::string method = "GMRES";                             ///< Iterative solver name (backend-specific; e.g. `"GMRES"`, `"FGMRES"`, `"CG"`, `"BICGSTAB"`).
    std::string preconditioner = "AMG";                       ///< Preconditioner name (`"NONE"` or empty disables; e.g. `"AMG"`, `"RELAXATION"`).
    std::optional<double> relative_tolerance;                 ///< Relative residual target; defaults to `1e-5` (`float`) or `1e-10` (`double`).
    double absolute_tolerance = 0;                            ///< Absolute residual target (`tau = max(abs_tol, rel_tol * reference)`).
    bool verify_residual = false;                             ///< Recompute true `b - A*x` after iteration and use its norm for `converged`.
    int maximum_iterations = 500;                             ///< Iteration cap (`0` checks only the initial residual without iterating).
    int restart_length = 50;                                  ///< Krylov subspace restart length (`Num Blocks` / `gmres_n_restart`).
    PreconditioningSide side = PreconditioningSide::Automatic; ///< Preconditioning side policy.
};

} // namespace krona::linalg
