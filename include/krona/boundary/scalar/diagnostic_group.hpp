#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>

namespace krona::boundary::scalar {

namespace detail {

/// @brief Errors reported by scalar boundary kernels.
enum Error : std::int32_t {
    BadRelation, ///< A sampled parameter, correction or relation coefficient is invalid.
    BadOutput,   ///< A computed face value is nonfinite or overflows the destination type.
    ErrorCount   ///< Number of allocated flag slots.
};

} // namespace detail

/// @brief Flags for errors found while evaluating scalar boundary conditions.
struct DiagnosticGroup : diagnostics::Layout<detail::ErrorCount, std::int32_t> {
    /// @brief Reports the first error found in this group.
    /// @tparam Read Callable that reads a flag from the completed batch.
    /// @param read Reads a flag by its enum value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(detail::BadRelation) == 0, "Scalar boundary: nonfinite parameter, correction or affine relation");
        mpi::require(read(detail::BadOutput) == 0, "Scalar boundary: nonfinite or unrepresentable boundary value");
    }
};

} // namespace krona::boundary::scalar
