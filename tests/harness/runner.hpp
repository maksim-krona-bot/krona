#pragma once

#include <harness/assertions.hpp>
#include <krona/execution/types.hpp>
#include <krona/execution/utils.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/runtime.hpp>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <source_location>
#include <span>
#include <string_view>
#include <utility>

namespace krona::test {

using Exec = execution::ExecutionSpace;                        ///< Configured Kokkos execution space.
using Index = LocalIndex;                                      ///< Signed local mesh index type.
using Real = StorageReal;                                      ///< Default stored floating-point type.
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<Index>>; ///< 1D range policy over local indices.

/// @brief Checks a condition in every build configuration, including Release.
/// @param condition Condition that must hold.
/// @param message Short description printed on failure.
/// @param where Source location captured automatically at the call site.
inline void check(bool condition, std::string_view message,
                  std::source_location where = std::source_location::current()) {
    detail::check_with(condition, message, where, detail::ThrowFailure{});
}

/// @brief Checks exact equality and prints expected/actual values on failure.
/// @tparam Actual Type of the computed value.
/// @tparam Expected Type of the reference value; must be comparable with `Actual` and streamable.
/// @param actual Computed value produced by the test.
/// @param expected Expected reference value.
/// @param message Short description printed on failure.
/// @param where Source location captured automatically at the call site.
template<class Actual, class Expected>
void equal(const Actual& actual, const Expected& expected, std::string_view message,
           std::source_location where = std::source_location::current()) {
    detail::equal_with(actual, expected, message, where, detail::ThrowFailure{});
}

/// @brief Checks that `actual` is finite and within an absolute tolerance of `expected`.
/// @tparam T Floating-point scalar type shared by all three numeric arguments.
/// @param actual Computed value produced by the test.
/// @param expected Expected reference value.
/// @param tolerance Non-negative absolute tolerance.
/// @param message Short description printed on failure.
/// @param where Source location captured automatically at the call site.
template<class T>
void near(T actual, T expected, T tolerance, std::string_view message,
          std::source_location where = std::source_location::current()) {
    detail::near_with(actual, expected, tolerance, message, where, detail::ThrowFailure{});
}

/// @brief Submits Kokkos work on `exec` and drains it before returning or propagating an exception.
/// @tparam Submit Zero-argument callable that submits work onto `exec`.
/// @param exec Execution-space instance running the submitted work.
/// @param submit Callable that enqueues device or host kernels.
/// @details Allocate referenced buffers outside `submit` so they stay alive if unwinding runs.
template<class Submit>
void complete(const Exec& exec, Submit&& submit) {
    execution::complete(exec, std::forward<Submit>(submit));
}

/// @brief Describes one runnable test case inside a Kokkos + MPI suite.
struct Case {
    std::string_view name;          ///< Case identifier accepted as the optional CLI argument.
    void (*function)(const Exec&);  ///< Entry point receiving the shared execution-space instance.
};

/// @brief Initializes MPI and Kokkos, then runs one named case or the entire suite.
/// @param argc Argument count passed from `main`.
/// @param argv Argument vector passed from `main`; accepts at most one case name.
/// @param suite Suite label printed in `RUN`/`PASS`/`FAIL` banners.
/// @param cases Span of registered test cases belonging to this suite.
/// @return `EXIT_SUCCESS` when all selected cases pass; `EXIT_FAILURE` on assertion failure.
inline int run(int argc, char** argv, std::string_view suite, std::span<const Case> cases) {
    mpi::Runtime mpi_runtime{argc, argv, mpi::ThreadLevel::funneled};

    try {
        Kokkos::ScopeGuard kokkos{argc, argv};
        check(argc <= 2, "Expected at most one test-case name");
        const std::string_view selected = argc == 2 ? argv[1] : "";
        Exec exec{};
        bool found = false;
        for (const auto& entry : cases) {
            if (!selected.empty() && selected != entry.name) continue;
            found = true;
            std::cout << "RUN  " << suite << '.' << entry.name << " [" << Exec::name() << "]\n";
            entry.function(exec);
            std::cout << "PASS " << suite << '.' << entry.name << '\n';
        }
        check(found, "Unknown test-case name");
        return EXIT_SUCCESS;
    } catch (const Failure&) {
        // Cases drain submitted work before this normal shutdown path.
        std::cerr << "FAIL " << suite << '\n';
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        mpi::fatal(error.what());
    } catch (...) {
        mpi::fatal("Unhandled test exception");
    }
}

} // namespace krona::test
