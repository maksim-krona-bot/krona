#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>

namespace krona::transport::scalar {
namespace detail {

/// @brief Names of the flags used in scalar assembly.
enum AssemblyFlag {
    BadSource,         ///< A source density is nonfinite.
    BadDiffusion,      ///< A diffusion coefficient or inner face conductance is unusable.
    BadBoundary,       ///< A diffusive boundary flux relation is invalid.
    BadCorrection,     ///< A correction is invalid or changes a boundary matrix slope.
    HasAnchor,         ///< Informational: a diffusive boundary flux has a positive owner coefficient.
    BadSystem,         ///< A contribution or target entry is invalid or unrepresentable.
    BadMassFlux,       ///< A convective face mass flux is nonfinite.
    BadInflow,         ///< A required boundary inflow value is missing or nonfinite.
    BadReconstruction, ///< A reconstructed increment is invalid.
    StatusCount        ///< Number of scalar flags.
};

} // namespace detail

/// @brief Flags for scalar assembly.
struct DiagnosticGroup : diagnostics::Layout<detail::StatusCount, std::int32_t> {
    /// @brief Reports the first error flag set in this group.
    /// @tparam Read Callable that reads a slot from the completed batch.
    /// @param read Reads a host flag by its enum value.
    /// @details `HasAnchor` is informational and is not treated as an error; read it via `has_local_diffusion_anchor()`.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(detail::BadSource) == 0, "Scalar transport: source density must be finite");
        mpi::require(read(detail::BadDiffusion) == 0, "Scalar diffusion: coefficient must be finite and positive");
        mpi::require(read(detail::BadBoundary) == 0, "Scalar diffusion: invalid affine boundary flux");
        mpi::require(read(detail::BadCorrection) == 0, "Scalar diffusion: invalid correction data or correction-dependent boundary slope");
        mpi::require(read(detail::BadMassFlux) == 0, "Scalar convection: mass flux must be finite");
        mpi::require(read(detail::BadInflow) == 0, "Scalar convection: missing or nonfinite inflow value");
        mpi::require(read(detail::BadReconstruction) == 0, "Scalar convection: invalid reconstructed increment");
        mpi::require(read(detail::BadSystem) == 0, "Scalar transport: nonfinite or unrepresentable contribution/target");
    }
};

} // namespace krona::transport::scalar
