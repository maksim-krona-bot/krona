#pragma once

#include <optional>
#include <string>
#include <type_traits>

namespace krona::linalg {

/// @brief Side on which the preconditioner `M` is applied during iteration.
enum class PreconditioningSide {
    Automatic, ///< Backend chooses (left for symmetric solvers like CG/MINRES, right otherwise).
    Left,      ///< Left preconditioning (`M^-1 A`).
    Right      ///< Right preconditioning (`A M^-1`).
};

/// @brief Optional Trilinos-specific overrides interpreted when `KRONA_LINALG_BACKEND=TRILINOS`.
/// @details Ignored by other backends (such as AmgX). Unset fields preserve backend defaults; explicit
///          `trilinos::SolverParameters` entries passed to `Solver` take precedence over these fields.
struct TrilinosOptions {
    std::optional<std::string> orthogonalization; ///< Belos orthogonalization policy (e.g. `"ICGS"`, `"IMGS"`, `"DGKS"`).
    std::optional<std::string> relaxation_type;   ///< Ifpack2 `RELAXATION` method (e.g. `"Jacobi"`, `"Gauss-Seidel"`, `"Symmetric Gauss-Seidel"`).
    std::optional<int> relaxation_sweeps;         ///< Positive sweep count for Ifpack2 `RELAXATION`.
    std::optional<double> relaxation_damping;     ///< Positive damping factor for Ifpack2 `RELAXATION`.
    std::optional<int> rbiluk_level_of_fill;      ///< Nonnegative fill level for Ifpack2 `RBILUK` (directly or inside `SCHWARZ`).
    int preconditioner_update_every = 1;          ///< Number of matrix revisions between numerical preconditioner refreshes (`>= 1`).
};

/// @brief Backend-independent solver selection and stopping controls.
/// @details `method` and `preconditioner` names are case-insensitive and interpreted by the active
///          backend (Trilinos or AmgX). All participating ranks must pass matching options.
struct SolverOptions {
    std::string method = "FGMRES";                             ///< Iterative solver name (backend-specific; e.g. `"GMRES"`, `"FGMRES"`, `"CG"`, `"BICGSTAB"`).
    std::string preconditioner = "RELAXATION";                 ///< Preconditioner name (`"NONE"` or empty disables; e.g. `"AMG"`, `"RELAXATION"`).
    std::optional<double> relative_tolerance;                  ///< Relative residual target; defaults to `1e-5` (`float`) or `1e-10` (`double`).
    double absolute_tolerance = 0;                             ///< Absolute residual target (`tau = max(abs_tol, rel_tol * reference)`).
    bool verify_residual = false;                              ///< Recompute true `b - A*x` after iteration and use its norm for `converged`.
    int maximum_iterations = 500;                              ///< Iteration cap (`0` checks only the initial residual without iterating).
    int restart_length = 50;                                   ///< Krylov subspace restart length (`Num Blocks` / `gmres_n_restart`).
    PreconditioningSide side = PreconditioningSide::Automatic; ///< Preconditioning side policy.
    TrilinosOptions trilinos{};                                ///< Optional Trilinos-only tuning overrides (ignored by AmgX).

    /// @brief Returns the explicit relative tolerance or the default for the linear system precision.
    /// @tparam Scalar Scalar type of the linear system.
    /// @return Relative stopping tolerance used by the backend.
    template<class Scalar>
    [[nodiscard]] double effective_relative_tolerance() const noexcept {
        return relative_tolerance.value_or(std::is_same_v<Scalar, float> ? 1.0e-5 : 1.0e-10);
    }
};

} // namespace krona::linalg
