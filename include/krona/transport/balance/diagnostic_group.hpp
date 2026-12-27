#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

namespace krona::transport::balance {

namespace detail {

/// @brief Error slots for volume sources and integrated face contributions.
enum Error {
    BadSource, ///< A source or source derivative is nonfinite.
    BadSystem, ///< Invalid geometry, entry, flux or sum.
    Count      ///< Number of diagnostics.
};

} // namespace detail

/// @brief Diagnostics for a finite-volume balance independent of any particular equation.
struct DiagnosticGroup : diagnostics::Layout<detail::Count> {
    /// @brief Reports any failure after the caller completes the batch.
    /// @tparam Read Host reader indexed by the error slots above.
    /// @param read Flags copied from the execution space.
    template<class Read>
    static void check(Read read) {
        mpi::require(!read(detail::BadSource), "Transport balance: source density must be finite, including derivatives");
        mpi::require(!read(detail::BadSystem), "Transport balance: invalid geometry, flux, entry or unrepresentable sum");
    }
};

} // namespace krona::transport::balance
