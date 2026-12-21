#pragma once

#include <mpi.h>

#include <cstddef>
#include <limits>
#include <source_location>
#include <string_view>
#include <algorithm>

namespace krona::mpi {

namespace detail {

/// @brief Reports a failed MPI call and terminates the job (or exits locally if MPI is inactive).
/// @param error_code Non-`MPI_SUCCESS` return code from the MPI call.
/// @param operation Short name of the MPI call that failed.
/// @param where Caller source location reported in the diagnostic.
[[noreturn]] void mpi_failure(
    int error_code,
    std::string_view operation,
    std::source_location where) noexcept;

} // namespace detail

/// @brief Checks an MPI return code and terminates the job on failure.
/// @details Set `MPI_ERRORS_RETURN` on the MPI object so errors are returned here instead of
///          aborting inside MPI. The fast path is a single comparison against `MPI_SUCCESS`.
/// @param error_code Return code from an MPI call.
/// @param operation Short name of the MPI call, printed if `error_code != MPI_SUCCESS`.
/// @param where Source location reported in the diagnostic.
inline void check(
    int error_code,
    std::string_view operation,
    std::source_location where = std::source_location::current()) noexcept {
    // Keep the successful path to a single comparison.
    if (error_code != MPI_SUCCESS) [[unlikely]] {
        detail::mpi_failure(error_code, operation, where);
    }
}

/// @brief Prints a fatal error to `stderr` and aborts `MPI_COMM_WORLD` if MPI is active.
/// @details If MPI is not active (or if `MPI_Abort` returns), exits locally with `std::_Exit(EXIT_FAILURE)`.
///          Does not unwind the stack or call `MPI_Finalize`.
/// @param message Error description to print.
/// @param where Source location reported in the diagnostic.
[[noreturn]] void fatal(
    std::string_view message,
    std::source_location where = std::source_location::current()) noexcept;

/// @brief Terminates the job via `fatal()` when `condition` is `false`.
/// @param condition Condition that must hold.
/// @param message Error description printed when `condition` is `false`.
/// @param where Source location reported in the diagnostic.
inline void require(
    bool condition,
    std::string_view message,
    std::source_location where = std::source_location::current()) noexcept {
    if (!condition) [[unlikely]] {
        fatal(message, where);
    }
}

/// @brief Runs a callable and turns any escaping exception into a fatal job error.
/// @details Standard exceptions report `error.what()`; unknown exceptions report a generic message.
///          Useful at `main()` or MPI boundaries where leaving exceptions uncaught could hang peer ranks.
/// @tparam Function Zero-argument callable type.
/// @param function Callable to invoke.
/// @param where Source location reported if an exception escapes.
/// @return Whatever `function()` returns.
template<class Function>
decltype(auto) guarded(
    Function&& function,
    std::source_location where = std::source_location::current()) noexcept {
    try {
        return std::forward<Function>(function)();
    } catch (const std::exception& error) {
        fatal(error.what(), where);
    } catch (...) {
        fatal("Unhandled non-standard exception", where);
    }
}

/// @brief Requires a container's size to equal `expected`, otherwise calls `fatal()`.
/// @tparam Array Host container or view type providing `size()`.
/// @param array Container to check.
/// @param expected Required exact element count.
/// @param message Error description printed on mismatch.
/// @param where Source location reported on failure.
template<class Array>
inline void require_size(
    const Array& array,
    std::size_t expected,
    const char* message = "Unexpected array size",
    std::source_location where = std::source_location::current()) {
    require(array.size() == expected, message, where);
}

/// @brief Requires a container to have at least `minimum` elements, otherwise calls `fatal()`.
/// @tparam Array Host container or view type providing `size()`.
/// @param array Container to check.
/// @param minimum Required lower bound on element count.
/// @param message Error description printed when too small.
/// @param where Source location reported on failure.
template<class Array>
inline void require_min_size(
    const Array& array,
    std::size_t minimum,
    const char* message = "Insufficient array size",
    std::source_location where = std::source_location::current()) {
    require(array.size() >= minimum, message, where);
}

/// @brief Validates host CSR row offsets against the row count and values array length.
/// @details Checks `rows < SIZE_MAX`, `offsets.size() == rows + 1`, `offsets[0] == 0`,
///          and `offsets[rows] == values.size()`. When `CheckMonotonicity` is `true`, also checks
///          `offsets[row] <= offsets[row + 1]` for every row. Does not inspect stored column indices.
/// @tparam Offsets Host array or view type providing `size()` and `operator[]` for offset endpoints.
/// @tparam Values Host container or view type providing `size()`.
/// @tparam CheckMonotonicity If `true`, verify that offsets are nondecreasing.
/// @param offsets CSR row-offset array.
/// @param values CSR value/index array paired with `offsets`.
/// @param rows Number of rows represented by `offsets`.
/// @param message Error description printed on failure.
/// @param where Source location reported on failure.
template<class Offsets, class Values, bool CheckMonotonicity = false>
inline void require_csr(
    const Offsets& offsets,
    const Values& values,
    std::size_t rows,
    const char* message = "Invalid CSR offsets",
    std::source_location where = std::source_location::current()) {
    require(rows < std::numeric_limits<std::size_t>::max(), message, where);
    require(offsets.size() == rows + 1, message, where);

    // Size is checked before reading either endpoint.
    require(offsets[0] == 0 && offsets[rows] == values.size(), message, where);

    if constexpr (CheckMonotonicity)
        for (std::size_t row = 0; row < rows; ++row)
            require(offsets[row] <= offsets[row + 1], message, where);
}

/// @brief Validates host peer offset arrays used for neighbor maps (such as halo send/receive maps).
/// @details Allows an empty `offsets` array when `peers == 0` as long as `entries == 0`.
///          Otherwise checks `offsets.size() == peers + 1`, `offsets.front() == 0`, and
///          `offsets.back() == entries`. When `CheckMonotonicity` is `true`, also verifies
///          nondecreasing order via `std::is_sorted`.
/// @tparam Offsets Host range type providing `empty()`, `size()`, `front()`, `back()`, `begin()`, and `end()`.
/// @tparam CheckMonotonicity If `true`, verify that offsets are sorted in nondecreasing order.
/// @param offsets Offset array indexed by peer.
/// @param peers Number of peers.
/// @param entries Expected total entry count referenced by `offsets`.
/// @param message Error description printed on shape/endpoint mismatch.
/// @param where Source location reported on failure.
template<class Offsets, bool CheckMonotonicity = false>
inline void require_offsets(
    const Offsets& offsets,
    std::size_t peers, 
    std::size_t entries,
    const char* message = "Invalid CSR offsets",
    std::source_location where = std::source_location::current()) {
    if (peers == 0 && offsets.empty()) {
        mpi::require(entries == 0, "Halo: map entries without peers");
        return;
    }
    mpi::require(offsets.size() == peers + 1 && offsets.front() == 0 &&
                    offsets.back() == entries, message, where);

    if constexpr (CheckMonotonicity)
        mpi::require(std::is_sorted(offsets.begin(), offsets.end()), "Offsets monotonisity failed", where);
}

/// @brief Multiplies two `std::size_t` values and calls `fatal()` on overflow.
/// @param a First factor.
/// @param b Second factor.
/// @param message Error description printed on overflow.
/// @param where Source location reported on failure.
/// @return Exact product `a * b`.
[[nodiscard]] inline std::size_t checked_product(
    std::size_t a,
    std::size_t b,
    const char* message = "Size product overflows size_t",
    std::source_location where = std::source_location::current()) {
    require(b == 0 || a <= std::numeric_limits<std::size_t>::max() / b, message, where);
    return a * b;
}


} // namespace krona::mpi
