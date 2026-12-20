#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>

namespace krona::transport::viscous {
    
namespace detail {

/// @brief Names of the flags used in viscous assembly.
enum class Error {
    InnerFace,    ///< Input or flux on an inner face is invalid.
    BoundaryFace, ///< Input or flux on a boundary face is invalid.
    Residual,     ///< A residual entry cannot store its contribution.
    Jacobian,     ///< The Jacobian or a matrix coefficient is invalid.
    Count         ///< Number of viscous flags.
};

} // namespace detail

/// @brief Viscous face and assembly errors.
struct DiagnosticGroup : diagnostics::Layout<detail::Error::Count, std::int32_t> {
    /// @brief Reports the first error found in this group.
    /// @tparam Read Callable that reads a slot from the completed batch.
    /// @param read Reads a host flag by its enum value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(detail::Error::InnerFace) == 0, "Viscous: invalid inner face input or flux");
        mpi::require(read(detail::Error::BoundaryFace) == 0, "Viscous: invalid boundary input or flux");
        mpi::require(read(detail::Error::Residual) == 0, "Viscous: residual overflow");
        mpi::require(read(detail::Error::Jacobian) == 0, "Viscous: invalid Jacobian or matrix coefficient");
    }
};

} // namespace krona::transport::viscous
