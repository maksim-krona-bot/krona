#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>

namespace krona::transport::transient {
    
namespace detail {

/// @brief Names of the flags used in time assembly.
enum class Diagnostic {
    BadMass,   ///< A cell multiplier is nonfinite or nonpositive.
    BadState,  ///< A candidate or history value is nonfinite in computation precision.
    BadSystem, ///< A diagonal entry, coefficient, contribution or sum is unusable.
    Count      ///< Number of slots reserved for temporal assembly.
};

} // namespace detail

/// @brief Errors in time contributions.
struct DiagnosticGroup : diagnostics::Layout<detail::Diagnostic::Count, std::int32_t> {
    /// @brief Reports the first error found in this group.
    /// @tparam Read Callable that reads a slot from the completed batch.
    /// @param read Reads a host flag by its enum value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(detail::Diagnostic::BadMass) == 0, "Transient: cell mass must be finite and positive");
        mpi::require(read(detail::Diagnostic::BadState) == 0, "Transient: time-layer values must be finite");
        mpi::require(read(detail::Diagnostic::BadSystem) == 0, "Transient: nonfinite or unrepresentable contribution/target");
    }
};

} // namespace krona::transport::transient
