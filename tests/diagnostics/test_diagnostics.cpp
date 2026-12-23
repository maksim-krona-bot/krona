#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/diagnostics/abort_errors.hpp>
#include <krona/diagnostics/device_errors.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/mpi/error.hpp>

#include <array>
#include <cstdint>

namespace {

using namespace krona::test;

/// @brief Independent boolean flags in the first status diagnostic group.
enum class StatusError {
    State, ///< State flag set during the second batch.
    Flux,  ///< Flux flag set during the first batch.
    Count  ///< Number of error slots.
};

/// @brief Diagnostics layout with a host check whose invocation count is verified by the test.
struct StatusErrors : krona::diagnostics::Layout<StatusError::Count> {
    static inline std::uint32_t checks = 0; ///< Number of times the host check has run.

    /// @brief Checks that the two device error slots contain boolean flags.
    /// @param read Callable that reads a slot from the completed batch.
    static void check(auto read) {
        krona::mpi::require(read(StatusError::State) <= 1 && read(StatusError::Flux) <= 1,
                            "Expected boolean flag values");
        ++checks;
    }
};

/// @brief Counter slots for the second status diagnostic group.
enum class Event {
    Fallback, ///< Counter used to check atomic additions above the 32-bit range.
    Count     ///< Number of counter slots.
};

using Events = krona::diagnostics::Layout<Event::Count, std::uint64_t>;

/// @brief Error flags recorded by the device-error evaluator test.
enum class DeviceError {
    ZeroInput, ///< Zero is outside the evaluator's input range.
    Count      ///< Number of slots.
};

using DeviceErrorsLayout = krona::diagnostics::Layout<DeviceError::Count>;

/// @brief Doubles a positive input or reports a failure to the caller's error handler.
/// @tparam Handler Error handler used by the evaluation (`AbortErrors` or `DeviceErrors`).
/// @param input Value to double.
/// @param errors Handler shared with the result writer.
/// @return Twice the input on success, or zero after reporting a failure.
template<class Handler>
KOKKOS_INLINE_FUNCTION std::uint32_t evaluate(std::uint32_t input, Handler errors) {
    if (input == 0) {
        errors.fail(DeviceError::ZeroInput, "Expected a positive input");
        return 0;
    }
    return input * 2;
}

/// @brief Exercises two diagnostic groups with different slot widths and reuses their storage.
/// @param exec Execution-space instance running the status batch kernels.
void status_case(const Exec& exec) {
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::uint32_t>>;
    krona::diagnostics::Status<Exec, StatusErrors, Events> status(exec);

    status.begin_async();
    check(status.pending(), "Expected an open batch");
    const auto errors = status.device_flags<StatusErrors>(exec);
    const auto events = status.device_flags<Events>(exec);
    constexpr auto increment = std::uint64_t{1} << 32;
    constexpr auto work_items = std::uint32_t{16};
    Kokkos::parallel_for("Test diagnostics: record mixed slots", Range(exec, 0, work_items),
        KOKKOS_LAMBDA(std::uint32_t) {
            errors.set(StatusError::Flux);
            events.add(Event::Fallback, increment);
        });
    const auto first = status.check();
    check(!status.pending(), "Batch remained open after check");
    equal(first.get<StatusErrors>(StatusError::Flux), std::uint32_t{1}, "Error flag was lost");
    equal(first.get<StatusErrors>(StatusError::State), std::uint32_t{0}, "Other error flag was modified");
    equal(first.get<Events>(Event::Fallback), increment * work_items, "Counter was lost or truncated");
    equal(StatusErrors::checks, std::uint32_t{1}, "Expected the completed group check to run once");

    status.begin_async();
    const auto next_errors = status.device_flags<StatusErrors>(exec);
    Kokkos::parallel_for("Test diagnostics: record error without counters", Range(exec, 0, 1),
        KOKKOS_LAMBDA(std::uint32_t) { next_errors.set(StatusError::State); });
    const auto second = status.check();
    equal(second.get<StatusErrors>(StatusError::State), std::uint32_t{1}, "Reused status lost the new flag");
    check(second.get<StatusErrors>(StatusError::Flux) == 0 && second.get<Events>(Event::Fallback) == 0,
          "Reused status retained values from the previous batch");
    check(first.get<StatusErrors>(StatusError::Flux) == 1 &&
              first.get<Events>(Event::Fallback) == increment * work_items,
          "A completed report changed when the status was reused");
    equal(StatusErrors::checks, std::uint32_t{2}, "Expected the completed group check to run again");
}

/// @brief Checks that a device error records a shared flag and skips only its own output.
/// @param exec Execution-space instance running the evaluation kernel.
void device_errors_case(const Exec& exec) {
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::uint32_t>>;
    krona::diagnostics::Status<Exec, DeviceErrorsLayout> status(exec);
    Kokkos::View<std::uint32_t*, typename Exec::memory_space> output("test/diagnostics/output", 3);

    Kokkos::deep_copy(exec, output, std::uint32_t{17});
    status.begin_async();
    const auto flags = status.device_flags(exec);
    Kokkos::parallel_for("Test diagnostic error handlers", Range(exec, 0, 3),
        KOKKOS_LAMBDA(std::uint32_t entry) {
            if (entry == 2) {
                const krona::diagnostics::AbortErrors errors;
                const auto result = evaluate(entry, errors);
                if (!errors.failed())
                    output(entry) = result;
                return;
            }

            bool failed = false;
            const krona::diagnostics::DeviceErrors<DeviceErrorsLayout> errors(flags, failed);
            const auto result = evaluate(entry, errors);
            if (!errors.failed())
                output(entry) = result;
        });
    const auto report = status.check();
    const auto written = host_snapshot(exec, output);

    equal(report.get<DeviceErrorsLayout>(DeviceError::ZeroInput), std::uint32_t{1},
          "Failure did not set the shared flag");
    equal(written(0), std::uint32_t{17}, "Failed evaluation changed its output");
    equal(written(1), std::uint32_t{2}, "Valid evaluation did not write its result");
    equal(written(2), std::uint32_t{4}, "Direct evaluation did not write its result");
}

} // namespace

/// @brief Runs diagnostics tests on the configured Kokkos execution space through the shared harness.
int main(int argc, char** argv) {
    constexpr std::array cases{
        Case{"status", status_case},
        Case{"device_errors", device_errors_case},
    };
    return krona::test::run(argc, argv, "diagnostics", cases);
}
