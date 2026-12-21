#pragma once

#include <krona/mpi/communicator.hpp>

#include <source_location>
#include <string_view>

namespace krona::mpi {

/// @brief Fixed-size record storing the first local failure of a preparation stage without allocating.
/// @details Copies up to 511 bytes of message text plus a null terminator so temporary strings and
///          `std::exception::what()` do not dangle. Create a fresh `LocalError` for each stage.
struct LocalError final {
    char message[512]{};          ///< Null-terminated copy of the first error message (truncated at 511 bytes).
    std::source_location where{}; ///< Source location of the first recorded failure.
    bool failed = false;          ///< `true` once a failure has been recorded.
};

/// @brief Records the first local error and its source location without making any MPI calls.
/// @details If `local.failed` is already `true`, subsequent calls are ignored so the root cause is kept.
///          An empty `message` is replaced with `"Unspecified local preparation failure"`.
/// @param local Error record to populate.
/// @param message Human-readable description of the failure.
/// @param where Source location of the failure.
void set_local_error(
    LocalError& local,
    std::string_view message,
    std::source_location where = std::source_location::current()) noexcept;

/// @brief Checks whether every rank succeeded locally; if any failed, prints one error and aborts `MPI_COMM_WORLD`.
/// @details Collective on a live communicator: performs one `MPI_Allreduce` (`MPI_MIN`) to select the
///          lowest failed rank. If any rank failed, only that rank prints its message to `stderr`, all
///          ranks synchronize at one `MPI_Barrier` so the output flushes, and then `MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE)`
///          terminates the job. Every rank—including failed ones—must call this in matching order.
/// @param comm Live intracommunicator shared by all participating ranks.
/// @param local Local error record produced by the preceding non-collective stage on this rank.
/// @param stage Short stage label printed in the failure diagnostic.
/// @param where Source location reported if the collective check itself fails.
void require_collective_success(
    CommView comm,
    const LocalError& local,
    std::string_view stage = "Local preparation",
    std::source_location where = std::source_location::current()) noexcept;

// All ranks, including failed ones, must call the check in matching order.
// Local preparation and its exception unwinding must not enter MPI collectives.
// Callers keep the communicator live and obey MPI's thread rules.

} // namespace krona::mpi
