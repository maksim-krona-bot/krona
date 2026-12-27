#pragma once

#include <Kokkos_Array.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::math {

/// @brief Small row-major matrix with inline storage and compile-time dimensions.
/// @tparam Real Floating-point scalar for each entry.
/// @tparam Rows Number of rows.
/// @tparam Columns Number of columns. Defaults to a square matrix.
template<class Real, std::size_t Rows, std::size_t Columns = Rows>
struct StaticMatrix {
    static_assert(Rows > 0 && Columns > 0 && std::is_floating_point_v<Real>);
    using value_type = Real;                      ///< Storage scalar.
    static constexpr std::size_t rows = Rows;     ///< Number of equations.
    static constexpr std::size_t cols = Columns;  ///< Number of variables.
    Kokkos::Array<Real, Rows * Columns> values{}; ///< Zero-initialized entries in row-major order.

    /// @brief Selects a writable entry.
    /// @param row,column Zero-based row and column.
    /// @return Reference to the selected entry.
    KOKKOS_INLINE_FUNCTION constexpr Real& operator()(std::size_t row, std::size_t column) noexcept {
        return values[Columns * row + column];
    }

    /// @brief Reads an entry.
    /// @param row,column Zero-based row and column.
    /// @return Value at the selected position.
    KOKKOS_INLINE_FUNCTION constexpr Real operator()(std::size_t row, std::size_t column) const noexcept {
        return values[Columns * row + column];
    }
};

/// @brief Multiplies two small matrices in their common arithmetic type.
/// @tparam A,B Scalar types of the two operands.
/// @tparam Rows,Inner,Columns Row count, contraction dimension and column count.
/// @param a Left operand.
/// @param b Right operand.
/// @return Product with Rows by Columns entries.
template<class A, class B, std::size_t Rows, std::size_t Inner, std::size_t Columns>
KOKKOS_INLINE_FUNCTION constexpr auto operator*(const StaticMatrix<A, Rows, Inner>& a,
                                                const StaticMatrix<B, Inner, Columns>& b) noexcept {
    using R = std::common_type_t<A, B>;
    StaticMatrix<R, Rows, Columns> result;
    for (std::size_t row = 0; row < Rows; ++row)
        for (std::size_t column = 0; column < Columns; ++column)
            for (std::size_t k = 0; k < Inner; ++k)
                result(row, column) += static_cast<R>(a(row, k)) * static_cast<R>(b(k, column));
    return result;
}

} // namespace krona::math
