#pragma once

#include <krona/math/static_matrix.hpp>
#include <Kokkos_Core.hpp>
#include <Kokkos_NumericTraits.hpp>

#include <type_traits>

namespace krona::transport::assembly::detail {

/// @brief Adds a scaled dense Jacobian block into an accumulator matrix.
/// @tparam A Arithmetic type used for accumulation.
/// @tparam R Scalar type of the block entries.
/// @tparam Rows,Columns Matrix dimensions shared by both operands.
/// @param sum Target matrix accumulator.
/// @param block Block contribution to add.
/// @param factor Scale factor (for example, signed face area).
template<class A, class R, std::size_t Rows, std::size_t Columns>
KOKKOS_INLINE_FUNCTION void accumulate_block(math::StaticMatrix<A, Rows, Columns>& sum, const math::StaticMatrix<R, Rows, Columns>& block, A factor) {
    for (std::size_t k = 0; k < sum.values.size(); ++k)
        sum.values[k] += factor * static_cast<A>(block.values[k]);
}

/// @brief Checks that value is finite and fits within Value's finite range.
/// @tparam Value Destination storage type.
/// @tparam Sum Source arithmetic type.
/// @param value Candidate value before narrowing conversion.
/// @return True if value is finite and |value| <= finite_max_v<Value>.
template<class Value, class Sum>
KOKKOS_INLINE_FUNCTION bool representable(Sum value) {
    using R = std::common_type_t<Value, Sum>;
    return Kokkos::isfinite(value) && Kokkos::abs(static_cast<R>(value)) <=
        static_cast<R>(Kokkos::finite_max_v<Value>);
}

/// @brief Adds a row of residual contributions to one cell.
/// @tparam A Arithmetic type used for the addition.
/// @tparam N Number of components in one residual row.
/// @tparam Output Writable residual storage with value_type and output(cell, component) access.
/// @param output Writable residual pack or view.
/// @param cell Local cell index.
/// @param sum Contributions in output order.
/// @return True after writing all components. If any result is nonfinite or
/// outside the storage type's range, returns false and leaves the row unchanged.
template<class A, std::size_t N, class Output>
KOKKOS_INLINE_FUNCTION bool add_row(Output output, std::size_t cell, const Kokkos::Array<A, N>& sum) {
    using Value = std::remove_const_t<typename Output::value_type>;
    Kokkos::Array<Value, N> result;
    for (std::size_t c = 0; c < result.size(); ++c) {
        const A next = static_cast<A>(output(cell, c)) + sum[c];
        if (!representable<Value>(next)) return false;
        result[c] = static_cast<Value>(next);
    }
    for (std::size_t c = 0; c < result.size(); ++c) output(cell, c) = result[c];
    return true;
}

/// @brief Adds a scaled dense block when each destination entry can represent the result.
/// @tparam Rows Number of equations in the block.
/// @tparam Columns Number of variables in the block.
/// @tparam Blocks Rank-three writable view indexed by (entry, row, column).
/// @tparam R Scalar type of the local Jacobian.
/// @tparam A Arithmetic type of factor.
/// @param blocks Target native matrix blocks.
/// @param entry Matrix block entry index.
/// @param block Local contribution to add.
/// @param factor Scale factor applied to block.
/// @return True after writing all entries, or false without modifying blocks on invalid entry or overflow.
template<std::size_t Rows, std::size_t Columns, class Blocks, class R, class A>
KOKKOS_INLINE_FUNCTION bool add_block(Blocks blocks, std::size_t entry,
                                      const math::StaticMatrix<R, Rows, Columns>& block, A factor) {
    using Value = typename Blocks::non_const_value_type;
    using Sum = std::common_type_t<Value, R, A>;
    if (entry >= blocks.extent(0)) return false;
    Kokkos::Array<Value, Rows * Columns> result;
    for (std::size_t row = 0; row < Rows; ++row)
        for (std::size_t column = 0; column < Columns; ++column) {
            const Sum next = static_cast<Sum>(blocks(entry, row, column)) +
                             static_cast<Sum>(factor) * static_cast<Sum>(block(row, column));
            if (!representable<Value>(next)) return false;
            result[row * Columns + column] = static_cast<Value>(next);
        }
    for (std::size_t row = 0; row < Rows; ++row)
        for (std::size_t column = 0; column < Columns; ++column)
            blocks(entry, row, column) = result[row * Columns + column];
    return true;
}

/// @brief Atomically adds a coefficient shared by boundary face work items and detects overflow.
/// @tparam Value Destination storage type.
/// @tparam A Arithmetic type of contribution.
/// @param destination Pointer to the shared target element.
/// @param contribution Value to add atomically.
/// @return True if contribution fits Value and the resulting sum is finite; false otherwise.
template<class Value, class A>
KOKKOS_INLINE_FUNCTION bool atomic_add(Value* destination, A contribution) {
    if (!representable<Value>(contribution)) return false;
    const auto value = static_cast<Value>(contribution);
    const auto previous = Kokkos::atomic_fetch_add(destination, value);
    return Kokkos::isfinite(previous + value);
}

} // namespace krona::transport::assembly::detail
