#pragma once

#include <harness/assertions.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/runtime.hpp>

#include <cstdlib>
#include <iostream>
#include <source_location>
#include <span>
#include <string_view>

namespace krona::test::host {

namespace detail {

// Active suite name on the MPI main thread; borrowed during run() for failure banners.
inline std::string_view suite_name;

/// @brief Failure policy that aborts MPI immediately instead of unwinding past collectives.
struct AbortFailure {
    /// @brief Prints the failing location and suite banner, then terminates MPI.
    /// @param message Short description printed on failure.
    /// @param where Source location captured at the assertion call site.
    [[noreturn]] void operator()(std::string_view message, std::source_location where) const {
        krona::test::detail::report_failure(message, where);
        if (!suite_name.empty())
            std::cerr << "FAIL " << suite_name << '\n';
        // Abort before unwinding test resources or leaving peer ranks waiting in a collective.
        mpi::fatal("Test check failed", where);
    }
};

} // namespace detail

/// @brief Checks a condition in every build mode and aborts MPI on failure.
/// @param condition Condition that must hold.
/// @param message Short description printed on failure.
/// @param where Source location captured automatically at the call site.
inline void check(bool condition, std::string_view message,
                  std::source_location where = std::source_location::current()) {
    krona::test::detail::check_with(condition, message, where, detail::AbortFailure{});
}

/// @brief Checks exact equality and aborts MPI with expected/actual values on failure.
/// @tparam Actual Type of the computed value.
/// @tparam Expected Type of the reference value; must be comparable with `Actual` and streamable.
/// @param actual Computed value produced by the test.
/// @param expected Expected reference value.
/// @param message Short description printed on failure.
/// @param where Source location captured automatically at the call site.
template<class Actual, class Expected>
void equal(const Actual& actual, const Expected& expected, std::string_view message,
           std::source_location where = std::source_location::current()) {
    krona::test::detail::equal_with(actual, expected, message, where, detail::AbortFailure{});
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
    krona::test::detail::near_with(actual, expected, tolerance, message, where, detail::AbortFailure{});
}

/// @brief Describes one host/MPI test executed identically on every rank without Kokkos.
struct Case {
    std::string_view name;          ///< Case identifier accepted as the optional CLI argument.
    void (*function)(mpi::CommView); ///< Entry point receiving the world communicator view.
};

/// @brief Initializes MPI and runs one named case or the full suite with rank-zero banners.
/// @param argc Argument count passed from `main`.
/// @param argv Argument vector passed from `main`; accepts at most one case name.
/// @param suite Suite label printed in `RUN`/`PASS`/`FAIL` banners.
/// @param cases Span of registered test cases belonging to this suite.
/// @return `EXIT_SUCCESS` when all selected cases pass on every rank.
inline int run(int argc, char** argv, std::string_view suite, std::span<const Case> cases) {
    mpi::Runtime runtime{argc, argv, mpi::ThreadLevel::funneled};
    const auto comm = mpi::CommView::world();
    detail::suite_name = suite;

    return mpi::guarded([&] {
        check(argc <= 2, "Expected at most one test-case name");
        const std::string_view selected = argc == 2 ? argv[1] : "";
        bool found = false;
        for (const auto& entry : cases) {
            if (!selected.empty() && selected != entry.name) continue;
            found = true;
            if (comm.rank() == 0)
                std::cout << "RUN  " << suite << '.' << entry.name << " [Host]\n" << std::flush;
            entry.function(comm);
            // Report success only after every rank has completed the case.
            mpi::barrier(comm);
            if (comm.rank() == 0)
                std::cout << "PASS " << suite << '.' << entry.name << '\n' << std::flush;
        }
        check(found, "Unknown test-case name");
        detail::suite_name = {};
        return EXIT_SUCCESS;
    });
}

} // namespace krona::test::host
