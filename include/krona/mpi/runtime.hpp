#pragma once

#include <mpi.h>

#include <source_location>
#include <string_view>
#include <thread>

namespace krona::mpi {

/// @brief MPI thread support levels accepted by `Runtime`.
enum class ThreadLevel : int {
    single = MPI_THREAD_SINGLE,         ///< Only one thread executes in the process.
    funneled = MPI_THREAD_FUNNELED,     ///< Multiple threads may run, but only the main thread calls MPI.
    serialized = MPI_THREAD_SERIALIZED, ///< Multiple threads may call MPI, one at a time.
    multiple = MPI_THREAD_MULTIPLE      ///< Multiple threads may call MPI concurrently.
};

/// @brief Returns the standard MPI name for a thread support level.
/// @param level Thread level to format.
/// @return Constant string view naming `level`, or `"invalid MPI thread level"` if out of range.
[[nodiscard]] constexpr std::string_view to_string(ThreadLevel level) noexcept {
    // String literals remain valid for the lifetime of the program.
    switch (level) {
    case ThreadLevel::single:     return "MPI_THREAD_SINGLE";
    case ThreadLevel::funneled:   return "MPI_THREAD_FUNNELED";
    case ThreadLevel::serialized: return "MPI_THREAD_SERIALIZED";
    case ThreadLevel::multiple:   return "MPI_THREAD_MULTIPLE";
    }
    return "invalid MPI thread level";
}

/// @brief RAII guard that initializes MPI or borrows an already-initialized MPI runtime.
/// @details If MPI is not yet initialized, this guard calls `MPI_Init_thread` and takes ownership so it
///          calls `MPI_Finalize` on `finalize()` or normal destruction. If MPI is already active, it
///          verifies the caller is on the MPI main thread and only borrows the runtime without finalizing it.
///          In both cases it requires the provided thread level to be at least `required`.
///          MPI cannot be reinitialized after `MPI_Finalize`. Release all owned MPI objects (communicators,
///          datatypes, halo exchangers) before finalizing or destroying an owning `Runtime`.
class Runtime final {
public:
    /// @brief Initializes or borrows MPI, forwarding command-line arguments if initialization runs.
    /// @param argc Reference to `main()` argument count.
    /// @param argv Reference to `main()` argument vector.
    /// @param required Minimum acceptable MPI thread support level.
    /// @param where Source location recorded for lifecycle diagnostics.
    Runtime(
        int& argc,
        char**& argv,
        ThreadLevel required = ThreadLevel::funneled,
        std::source_location where = std::source_location::current()) noexcept;

    /// @brief Initializes or borrows MPI without passing command-line arguments.
    /// @param required Minimum acceptable MPI thread support level.
    /// @param where Source location recorded for lifecycle diagnostics.
    explicit Runtime(
        ThreadLevel required = ThreadLevel::funneled,
        std::source_location where = std::source_location::current()) noexcept;

    /// @brief Finalizes an owned MPI runtime on normal exit; aborts if unwinding an exception.
    /// @details Does nothing for borrowed guards or if `finalize()` was already called.
    ~Runtime() noexcept;

    /// @brief Runtime ownership cannot be copied.
    Runtime(const Runtime&) = delete;
    /// @brief Runtime ownership cannot be copy-assigned.
    Runtime& operator=(const Runtime&) = delete;

    /// @brief Runtime guards cannot be moved to another object or thread.
    Runtime(Runtime&&) = delete;
    /// @brief Runtime guards cannot be move-assigned.
    Runtime& operator=(Runtime&&) = delete;

    /// @brief Reports whether this guard called `MPI_Init_thread` and owns finalization.
    /// @return `true` if this guard owns MPI initialization (until finalized); `false` otherwise.
    [[nodiscard]] bool owns_mpi() const noexcept { return owns_mpi_; }

    /// @brief Returns the thread support level reported by MPI at construction time.
    /// @return Cached provided `ThreadLevel`.
    [[nodiscard]] ThreadLevel thread_level() const noexcept { return provided_; }

    /// @brief Finalizes owned MPI collectively, or marks a borrowed guard as closed.
    /// @details Must be called from the thread that constructed this `Runtime`. Repeated calls are no-ops.
    ///          For an owned runtime, aborts if MPI was finalized externally or during exception unwinding.
    /// @param where Source location reported on lifecycle errors.
    void finalize(std::source_location where = std::source_location::current()) noexcept;

private:
    /// @brief Shared implementation for initializing or borrowing MPI.
    /// @param argc Optional pointer to argument count (`nullptr` when omitted).
    /// @param argv Optional pointer to argument vector (`nullptr` when omitted).
    /// @param required Minimum acceptable MPI thread support level.
    /// @param where Source location recorded for diagnostics.
    Runtime(
        int* argc,
        char*** argv,
        ThreadLevel required,
        std::source_location where) noexcept;

    /// @brief Verifies the caller is the construction thread without making MPI calls.
    /// @param where Source location reported if called from another thread.
    void require_construction_thread(std::source_location where) const noexcept;

    std::thread::id construction_thread_;        ///< Thread that created this guard and must finalize it.
    std::source_location origin_;                ///< Construction call site reused when the destructor finalizes MPI.
    ThreadLevel provided_ = ThreadLevel::single; ///< Actual thread level returned by MPI.
    bool owns_mpi_ = false;                      ///< True while this guard is responsible for calling `MPI_Finalize`.
    bool closed_ = false;                        ///< True after `finalize()` has completed.
};

} // namespace krona::mpi