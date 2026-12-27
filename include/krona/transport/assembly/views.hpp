#pragma once

#include <krona/execution/types.hpp>

namespace krona::transport::assembly {

/// @brief Borrows only matrix coefficients and their entry map for Jacobian assembly.
/// @tparam Values Writable rank-one matrix view indexed by native entry ID.
/// @tparam Entries Map from local rows and faces to entries in `values`.
template<class Values, class Entries>
struct MatrixView {
    Values values;   ///< Writable scalar slice of CSR or BSR entries.
    Entries entries; ///< Entry map for this slice.
};

/// @brief Borrows a matrix coefficient slice, its RHS and the entry map for scalar assembly.
/// @tparam Values Writable rank-one matrix view indexed by native entry ID.
/// @tparam Rhs Writable rank-one RHS view indexed by owned cell ID. The view can be strided.
/// @tparam Entries Map from local rows and faces to entries in `values`.
/// @details Initialize the writable slices before the first additive contribution.
template<class Values, class Rhs, class Entries>
struct SystemView {
    Values values;   ///< Matrix coefficients for the selected scalar equation.
    Rhs rhs;         ///< Right-hand side for the same scalar equation.
    Entries entries; ///< Entry map for the layout and numbering of this matrix.
};

/// @brief Borrows the writable matrix blocks and the locations where face contributions go.
/// @tparam Blocks Rank-three native view indexed by entry, row variable and column variable.
/// @tparam Entries Device map produced by the face assembly plan for those blocks.
template<class Blocks, class Entries>
struct BlockView {
    Blocks blocks;   ///< Writable native blocks; assembly increments their existing coefficients.
    Entries entries; ///< Diagonal entries and off-diagonal entries for each face side.
};

} // namespace krona::transport::assembly
