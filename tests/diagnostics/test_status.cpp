#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/runtime.hpp>

#include <Kokkos_Core.hpp>
#include <cstdint>

namespace {

/// @brief Independent boolean flags in the first diagnostic group.
enum class Error {
    State, ///< State flag set during the second batch.
    Flux,  ///< Flux flag set during the first batch.
    Count  ///< Number of error slots.
};

/// @brief Diagnostics with a host check whose invocations can be verified by the test.
struct Errors : krona::diagnostics::Layout<Error::Count> {
    static inline std::uint32_t checks = 0; ///< Number of times the host check has run.

    /// @brief Checks that the two device error slots contain boolean flags.
    /// @param read Callable that reads a slot from the completed batch.
    static void check(auto read) {
        krona::mpi::require(read(Error::State) <= 1 && read(Error::Flux) <= 1, "Expected boolean flag values");
        ++checks;
    }
};

/// @brief Counter slots for the second diagnostic group.
enum class Event {
    Fallback, ///< Counter used to check atomic additions above the 32-bit range.
    Count     ///< Number of counter slots.
};
using Events = krona::diagnostics::Layout<Event::Count, std::uint64_t>;

/// @brief Exercises two groups with different slot widths and reuses their storage.
void test_status() {
    using Exec = krona::execution::ExecutionSpace;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::uint32_t>>;
    const Exec exec;
    krona::diagnostics::Status<Exec, Errors, Events> status(exec);

    status.begin_async();
    krona::mpi::require(status.pending(), "Expected an open batch");
    const auto errors = status.device_flags<Errors>(exec);
    const auto events = status.device_flags<Events>(exec);
    constexpr auto increment = std::uint64_t{1} << 32;
    constexpr auto work_items = std::uint32_t{16};
    Kokkos::parallel_for("Test diagnostics: record mixed slots", Range(exec, 0, work_items),
        KOKKOS_LAMBDA(std::uint32_t) {
            errors.set(Error::Flux);
            events.add(Event::Fallback, increment);
        });
    const auto first = status.check();
    krona::mpi::require(!status.pending(), "Batch remained open after check");
    krona::mpi::require(first.get<Errors>(Error::Flux) == 1, "Error flag was lost");
    krona::mpi::require(first.get<Errors>(Error::State) == 0, "Other error flag was modified");
    krona::mpi::require(first.get<Events>(Event::Fallback) == increment * work_items, "Counter was lost or truncated");
    krona::mpi::require(Errors::checks == 1, "Expected the completed group check to run once");

    status.begin_async();
    const auto next_errors = status.device_flags<Errors>(exec);
    Kokkos::parallel_for("Test diagnostics: record error without counters", Range(exec, 0, 1),
        KOKKOS_LAMBDA(std::uint32_t) { next_errors.set(Error::State); });
    const auto second = status.check();
    krona::mpi::require(second.get<Errors>(Error::State) == 1, "Reused status lost the new flag");
    krona::mpi::require(second.get<Errors>(Error::Flux) == 0 && second.get<Events>(Event::Fallback) == 0,
                        "Reused status retained values from the previous batch");
    krona::mpi::require(first.get<Errors>(Error::Flux) == 1 && first.get<Events>(Event::Fallback) == increment * work_items,
                        "A completed report changed when the status was reused");
    krona::mpi::require(Errors::checks == 2, "Expected the completed group check to run again");
}

} // namespace

/// @brief Runs diagnostics tests on the configured Kokkos execution space.
/// @param argc Number of command-line arguments.
/// @param argv Command-line arguments for the MPI and Kokkos runtimes.
/// @return Zero on success.
int main(int argc, char** argv) {
    krona::mpi::Runtime mpi(argc, argv, krona::mpi::ThreadLevel::funneled);
    const Kokkos::ScopeGuard kokkos(argc, argv);
    return krona::mpi::guarded([] {
        test_status();
        return 0;
    });
}
