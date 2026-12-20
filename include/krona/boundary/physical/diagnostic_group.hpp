#pragma once

#include <krona/diagnostics/layout.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>

namespace krona::boundary::physical {

/// @brief Failure categories recorded independently across all faces in a batch.
enum class Error : std::int32_t {
    Parameters,      ///< An invalid sampled condition parameter or direction.
    Interior,        ///< Invalid primitive input supplied by the reader.
    State,           ///< Invalid face or exterior state produced by the closure.
    Relation,        ///< Invalid explicit correction or affine temperature relation.
    Output,          ///< A state value outside the destination field's representable range.
    Characteristics, ///< Incompatible inlet, outlet or backflow data.
    Unsupported,     ///< A missing capability or law needed by the assigned condition.
    Count            ///< Number of device flag slots.
};

/// @brief Flags for errors found while evaluating physical boundary conditions.
struct DiagnosticGroup : diagnostics::Layout<Error::Count, std::int32_t> {
    /// @brief Reports the first error found in this group.
    /// @tparam Read Callable that reads a flag from the completed batch.
    /// @param read Reads a flag by its enum value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(Error::Parameters) == 0, "Physical boundary: invalid sampled parameter or direction");
        mpi::require(read(Error::Interior) == 0, "Physical boundary: invalid interior primitive state");
        mpi::require(read(Error::Characteristics) == 0, "Physical boundary: incompatible characteristic or backflow data");
        mpi::require(read(Error::Unsupported) == 0, "Physical boundary: unsupported condition/model combination");
        mpi::require(read(Error::Relation) == 0, "Physical boundary: invalid temperature relation or correction");
        mpi::require(read(Error::State) == 0, "Physical boundary: invalid face or exterior primitive state");
        mpi::require(read(Error::Output) == 0, "Physical boundary: unrepresentable primitive output");
    }
};

} // namespace krona::boundary::physical
