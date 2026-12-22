#pragma once

#include <krona/mpi/communicator.hpp>

#include <memory>

namespace krona::linalg {

/// @brief RAII guard owning the active linear-algebra backend runtime (Trilinos or AmgX).
/// @details Construct after MPI initialization and before creating any algebra objects. Keep `comm`
///          alive and destroy all matrices, vectors, patterns, and solvers before this guard exits.
///          Borrows an active Kokkos runtime, or initializes and finalizes Kokkos through the backend.
class Runtime {
public:
    /// @brief Initializes the backend runtime (and Kokkos if not yet initialized).
    /// @param comm Live MPI communicator used for backend initialization.
    explicit Runtime(mpi::CommView comm);
    /// @brief Finalizes backend resources (and Kokkos if this guard initialized it).
    ~Runtime();

    /// @brief Runtime guards cannot be copied.
    Runtime(const Runtime&) = delete;
    /// @brief Runtime guards cannot be copy-assigned.
    Runtime& operator=(const Runtime&) = delete;

private:
    struct State;                   ///< Backend-specific runtime state (defined in `src/linalg/<backend>/runtime.cpp`).
    std::unique_ptr<State> state_;  ///< Owned backend runtime handle.
};

} // namespace krona::linalg
