#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Names of the diagnostic flags recorded by incompressible transport kernels.
enum class AssemblyFlag {
    BadViscosity,  ///< Dynamic viscosity is nonfinite or negative.
    BadBoundary,   ///< A boundary condition is unsupported, has invalid geometry, or failed evaluation.
    BadCorrection, ///< An explicit tangential velocity correction is nonfinite.
    BadBackflow,   ///< Reverse flow occurred at a pressure outlet without a valid backflow policy.
    BadSystem,     ///< A matrix or RHS contribution is nonfinite or unrepresentable.
    Count          ///< Number of incompressible diagnostic slots.
};

} // namespace detail

/// @brief Diagnostic flag layout for incompressible transport assembly.
struct DiagnosticGroup : diagnostics::Layout<detail::AssemblyFlag::Count, std::int32_t> {
    /// @brief Reports the first error flag set in this group.
    /// @tparam Read Callable that reads a slot count from the completed batch.
    /// @param read Reads a host flag count by its `detail::AssemblyFlag` enum value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(detail::AssemblyFlag::BadViscosity) == 0,
                     "Incompressible transport: viscosity must be finite and nonnegative");
        mpi::require(read(detail::AssemblyFlag::BadBoundary) == 0,
                     "Incompressible transport: unsupported or invalid boundary condition");
        mpi::require(read(detail::AssemblyFlag::BadCorrection) == 0,
                     "Incompressible transport: invalid velocity correction");
        mpi::require(read(detail::AssemblyFlag::BadBackflow) == 0,
                     "Incompressible transport: reverse flow at pressure outlet rejected or invalid");
        mpi::require(read(detail::AssemblyFlag::BadSystem) == 0,
                     "Incompressible transport: nonfinite or unrepresentable matrix/RHS contribution");
    }
};

} // namespace krona::transport::incompressible
