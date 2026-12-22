#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/mpi/communicator.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace krona::linalg::amgx {

/// @brief Owns the uploaded AmgX graph, coefficient storage, and native vector workspace.
class System {
public:
    /// @brief Uploads a scalar or block CSR matrix to AmgX (collective across `comm`).
    /// @details Ranks with `local_rows == 0` participate in communicator splitting but leave `active() == false`.
    /// @param comm Live communicator covering all ranks (including empty ones).
    /// @param single_precision `true` for `AMGX_mode_dFFI` (`float`), `false` for `AMGX_mode_dDDI` (`double`).
    /// @param global_rows Total row/block-row count across active ranks.
    /// @param local_rows Row/block-row count owned by this rank.
    /// @param width Square block dimension (`1` for CSR, `B` for BSR).
    /// @param offsets Local CSR row offsets (`size() == local_rows + 1`).
    /// @param columns Dense 64-bit global AmgX column numbers.
    /// @param partition Global row offsets across active ranks.
    /// @param coefficients Device pointer to row-major coefficients in assembly order.
    System(mpi::CommView comm, bool single_precision, int global_rows, int local_rows, int width,
           std::span<const int> offsets, std::span<const std::int64_t> columns,
           std::span<const std::int64_t> partition, const void* coefficients);
    /// @brief Destroys owned AmgX matrix and vector handles.
    ~System();

    /// @brief Replaces uploaded coefficients in place via `AMGX_matrix_replace_coefficients`.
    /// @param coefficients Device pointer matching the originally uploaded entry count and layout.
    void replace_coefficients(const void* coefficients);
    /// @brief Computes `y = A * x` on device using AmgX's uploaded matrix and internal vectors.
    /// @param x Device pointer to input values.
    /// @param y Device pointer to output values.
    void multiply(const void* x, void* y);
    /// @brief Reports whether this rank owns rows and holds live AmgX handles.
    /// @return `true` if active on this rank; `false` for empty ranks.
    [[nodiscard]] bool active() const noexcept;

private:
    friend class NativeSolver;
    struct State;                   ///< Pimpl hiding CUDA and AmgX handles from public headers.
    std::unique_ptr<State> state_;  ///< Owned native state.
};

/// @brief Translates `SolverOptions` into an AmgX config string and validates supported methods.
/// @param options Common solver, preconditioner, side, and iteration controls.
/// @return AmgX `config_version=2,...` configuration string.
std::string solver_configuration(const SolverOptions& options);

/// @brief Raw iteration count and convergence status returned by a single AmgX solve call.
struct NativeResult {
    int iterations = 0;    ///< Iterations executed by AmgX on this rank.
    bool converged = true; ///< `true` if `AMGX_solver_get_status` returned `AMGX_SOLVE_SUCCESS`.
};

/// @brief Owns one AmgX solver handle bound to the matrix inside `System`.
/// @details `System` must outlive this object.
class NativeSolver {
public:
    /// @brief Creates the AmgX config and solver handle (no-op on empty ranks).
    /// @param system Uploaded AmgX system that will be solved.
    /// @param configuration Config string returned by `solver_configuration()`.
    NativeSolver(System& system, const std::string& configuration);
    /// @brief Destroys the owned AmgX solver and config handles.
    ~NativeSolver();

    /// @brief Runs `AMGX_solver_setup` on the current coefficients in `system`.
    void prepare();
    /// @brief Runs one AmgX solve with the given absolute residual target.
    /// @param rhs Device pointer to right-hand side values.
    /// @param solution Device pointer holding initial guess on entry and result on return.
    /// @param tolerance Absolute L2 residual stopping threshold.
    /// @param zero_guess If `true`, calls `AMGX_solver_solve_with_0_initial_guess`.
    /// @return Rank-local iteration count and convergence flag.
    [[nodiscard]] NativeResult solve(const void* rhs, void* solution, double tolerance, bool zero_guess);

private:
    struct State;                   ///< Pimpl hiding AmgX solver and config handles.
    std::unique_ptr<State> state_;  ///< Owned native state.
};

} // namespace krona::linalg::amgx
