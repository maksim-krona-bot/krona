#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

namespace krona::transport::euler {
    
namespace detail {

/// @brief Entries written by the Euler kernels during an assembly batch.
enum Diagnostic {
    BadState,                ///< An input cell has an inadmissible thermodynamic state.
    BadBoundary,             ///< The boundary closure produced an inadmissible exterior state.
    BadFlux,                 ///< The Riemann solver could not provide a usable flux.
    BadOutput,               ///< A residual contribution or sum cannot be stored.
    BadJacobian,             ///< A derivative, native block index or coefficient is invalid.
    ReconstructionFallbacks, ///< Number of reconstructed sides replaced by their cell state.
    RiemannFallbacks,        ///< Number of flux evaluations accepted with the solver's fallback.
    DiagnosticCount          ///< Number of Euler slots.
};

} // namespace detail

/// @brief Flux errors and fallback counts.
struct DiagnosticGroup : diagnostics::Layout<detail::DiagnosticCount, unsigned long long> {
    /// @brief Reports the first error found in this group.
    /// @tparam Read Callable that reads a slot from the completed batch.
    /// @param read Reads a host flag by its enum value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(detail::BadState) == 0, "Euler: invalid cell thermodynamic state");
        mpi::require(read(detail::BadBoundary) == 0, "Euler: invalid exterior boundary state");
        mpi::require(read(detail::BadFlux) == 0, "Euler: Riemann solver rejected a face state or fan");
        mpi::require(read(detail::BadOutput) == 0, "Euler: nonfinite or unrepresentable residual");
        mpi::require(read(detail::BadJacobian) == 0, "Euler: invalid Jacobian derivative, block entry or coefficient");
    }
};

} // namespace krona::transport::euler
