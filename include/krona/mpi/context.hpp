#pragma once

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <source_location>

namespace krona::mpi {

/// @brief Reports whether MPI initialization has completed.
/// @details Remains `true` after `MPI_Finalize`. Safe to call before initialization and after finalization.
/// @return `true` if `MPI_Initialized` succeeds and reports initialized; `false` otherwise.
[[nodiscard]] inline bool is_initialized() noexcept {
    // This query is valid before initialization and after finalization.
    int initialized = 0;
    return MPI_Initialized(&initialized) == MPI_SUCCESS && initialized != 0;
}

/// @brief Reports whether MPI finalization has completed.
/// @details Safe to call before initialization and after finalization.
/// @return `true` if `MPI_Finalized` succeeds and reports finalized; `false` otherwise.
[[nodiscard]] inline bool is_finalized() noexcept {
    // This query is valid even outside MPI's active lifetime.
    int finalized = 0;
    return MPI_Finalized(&finalized) == MPI_SUCCESS && finalized != 0;
}

/// @brief Reports whether MPI is currently initialized and not yet finalized.
/// @details Safe to call at any point in the program lifetime.
/// @return `true` if both MPI state queries succeed and report active MPI; `false` otherwise.
[[nodiscard]] inline bool is_active() noexcept {
    // Do not treat a failed state query as an active MPI context.
    if (!is_initialized()) {
        return false;
    }

    int finalized = 0;
    return MPI_Finalized(&finalized) == MPI_SUCCESS && finalized == 0;
}

/// @brief Queries the thread support level provided by MPI.
/// @details MPI must be active when calling this function.
/// @return Provided `MPI_THREAD_*` constant (for example, `MPI_THREAD_FUNNELED`).
[[nodiscard]] inline int thread_level() noexcept {
    // Query the actual support level, which may differ from the requested one.
    int provided = MPI_THREAD_SINGLE;
    MPI_Query_thread(&provided);
    return provided;
}

/// @brief Reports whether the calling thread initialized MPI.
/// @details MPI must be active when calling this function.
/// @return `true` if `MPI_Is_thread_main` reports this is the main thread.
[[nodiscard]] inline bool is_main_thread() noexcept {
    // Ask MPI rather than tracking a separate C++ thread identifier.
    int main_thread = 0;
    MPI_Is_thread_main(&main_thread);
    return main_thread != 0;
}

/// @brief Terminates the local process if the caller is not the MPI main thread.
/// @details MPI must be active when calling this function. On mismatch, prints a diagnostic to `stderr`
///          and calls `std::_Exit(EXIT_FAILURE)` without making further MPI calls.
/// @param where Source location reported in the fatal diagnostic.
inline void require_main_thread(std::source_location where = std::source_location::current()) noexcept {
    if (!is_main_thread()) {
        // Do not call MPI_Abort or query MPI from a forbidden thread.
        std::fprintf(stderr,
                     "[KRONA fatal] This operation requires the MPI main thread\n"
                     "  at %s:%lu (%s)\n",
                     where.file_name(), static_cast<unsigned long>(where.line()),
                     where.function_name());
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }
}

} // namespace krona::mpi