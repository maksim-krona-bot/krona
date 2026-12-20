#include <krona/diagnostics/abort_errors.hpp>
#include <krona/diagnostics/device_errors.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/runtime.hpp>

#include <Kokkos_Core.hpp>

#include <cstdint>

namespace {

/// @brief Error flags recorded by the test evaluator.
enum class Error {
    ZeroInput, ///< Zero is outside the evaluator's input range.
    Count      ///< Number of slots.
};

using Errors = krona::diagnostics::Layout<Error::Count>;

/// @brief Doubles a positive input or reports a failure to the caller.
/// @tparam Handler Error handler used by the evaluation.
/// @param input Value to double.
/// @param errors Handler shared with the result writer.
/// @return Twice the input on success, or zero after reporting a failure.
template<class Handler>
KOKKOS_INLINE_FUNCTION std::uint32_t evaluate(std::uint32_t input, Handler errors) {
    if (input == 0) {
        errors.fail(Error::ZeroInput, "Expected a positive input");
        return 0;
    }
    return input * 2;
}

/// @brief Checks that a failure records a shared flag and skips only its own output.
void test_device_errors() {
    using Exec = krona::execution::ExecutionSpace;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::uint32_t>>;
    const Exec exec;
    krona::diagnostics::Status<Exec, Errors> status(exec);
    Kokkos::View<std::uint32_t*, typename Exec::memory_space> output("test/diagnostics/output", 3);

    Kokkos::deep_copy(exec, output, std::uint32_t{17});
    status.begin_async();
    const auto flags = status.device_flags(exec);
    Kokkos::parallel_for("Test diagnostic error handlers", Range(exec, 0, 3),
        KOKKOS_LAMBDA(std::uint32_t entry) {
            if (entry == 2) {
                const krona::diagnostics::AbortErrors errors;
                const auto result = evaluate(entry, errors);
                if (!errors.failed()) output(entry) = result;
                return;
            }

            bool failed = false;
            const krona::diagnostics::DeviceErrors<Errors> errors(flags, failed);
            const auto result = evaluate(entry, errors);
            if (!errors.failed()) output(entry) = result;
        });
    const auto report = status.check();
    const auto written = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);

    krona::mpi::require(report.get<Errors>(Error::ZeroInput) == 1, "Failure did not set the shared flag");
    krona::mpi::require(written(0) == 17, "Failed evaluation changed its output");
    krona::mpi::require(written(1) == 2, "Valid evaluation did not write its result");
    krona::mpi::require(written(2) == 4, "Direct evaluation did not write its result");
}

} // namespace

/// @brief Exercises diagnostic error handlers on the configured Kokkos execution space.
/// @param argc Number of command-line arguments.
/// @param argv Arguments for MPI and Kokkos.
/// @return Zero on success.
int main(int argc, char** argv) {
    krona::mpi::Runtime mpi(argc, argv, krona::mpi::ThreadLevel::funneled);
    const Kokkos::ScopeGuard kokkos(argc, argv);
    return krona::mpi::guarded([] {
        test_device_errors();
        return 0;
    });
}
