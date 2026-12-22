#pragma once

#include <cmath>
#include <exception>
#include <iostream>
#include <source_location>
#include <string_view>

namespace krona::test {

/// @brief Exception thrown by Kokkos-based test assertions so scope guards can unwind normally.
class Failure final : public std::exception {
public:
    /// @brief Returns a static summary message for the failed check.
    /// @return Null-terminated description of the failure.
    [[nodiscard]] const char* what() const noexcept override { return "Test check failed"; }
};

namespace detail {

/// @brief Prints a failure location and message to standard error.
/// @param message Short description of the violated expectation.
/// @param where Source location captured at the assertion call site.
inline void report_failure(std::string_view message, std::source_location where) {
    std::cerr << where.file_name() << ':' << where.line() << ": " << message << '\n';
}

/// @brief Checks a boolean condition and invokes `on_fail` with the failure location when false.
/// @tparam OnFail Callable invoked as `on_fail(message, where)` when `condition` is false.
/// @param condition Condition that must hold.
/// @param message Short description printed on failure.
/// @param where Source location captured at the assertion call site.
/// @param on_fail Failure policy (throws for single-rank Kokkos tests, aborts MPI for host collectives).
template<class OnFail>
inline void check_with(bool condition, std::string_view message,
                       std::source_location where, OnFail&& on_fail) {
    if (condition) return;
    on_fail(message, where);
}

/// @brief Checks exact equality and prints both values before invoking `on_fail`.
/// @tparam Actual Type of the computed value.
/// @tparam Expected Type of the reference value; must be equality-comparable with `Actual` and streamable.
/// @tparam OnFail Callable invoked as `on_fail(message, where)` on mismatch.
/// @param actual Computed value produced by the test.
/// @param expected Expected reference value.
/// @param message Short description printed on failure.
/// @param where Source location captured at the assertion call site.
/// @param on_fail Failure policy.
template<class Actual, class Expected, class OnFail>
inline void equal_with(const Actual& actual, const Expected& expected,
                       std::string_view message, std::source_location where, OnFail&& on_fail) {
    if (actual == expected) return;
    std::cerr << "  expected=" << expected << " actual=" << actual << '\n';
    on_fail(message, where);
}

/// @brief Checks that `actual` is finite and within `tolerance` of `expected`.
/// @tparam T Floating-point scalar shared by `actual`, `expected`, and `tolerance`.
/// Keeping a single deduced type catches accidental double/float mismatches in precision tests.
/// @tparam OnFail Callable invoked as `on_fail(message, where)` on mismatch.
/// @param actual Computed value produced by the test.
/// @param expected Expected reference value.
/// @param tolerance Non-negative absolute tolerance.
/// @param message Short description printed on failure.
/// @param where Source location captured at the assertion call site.
/// @param on_fail Failure policy.
template<class T, class OnFail>
inline void near_with(T actual, T expected, T tolerance,
                      std::string_view message, std::source_location where, OnFail&& on_fail) {
    if (std::isfinite(actual) && std::abs(actual - expected) <= tolerance) return;
    std::cerr << "  expected=" << expected << " actual=" << actual
              << " tolerance=" << tolerance << '\n';
    on_fail(message, where);
}

/// @brief Default failure policy for tests that unwind through `krona::test::Failure`.
struct ThrowFailure {
    /// @brief Reports the failing location and throws `Failure`.
    /// @param message Short description printed on failure.
    /// @param where Source location captured at the assertion call site.
    [[noreturn]] void operator()(std::string_view message, std::source_location where) const {
        report_failure(message, where);
        throw Failure{};
    }
};

} // namespace detail

} // namespace krona::test
