#pragma once

#include <cstddef>
#include <limits>

namespace krona::numerics::reconstruction {

/// @brief Selects owned cells in [begin, end). The default end includes all owned cells.
struct CellRange {
    std::size_t begin = 0;                                     ///< First owned cell index in the interval.
    std::size_t end = std::numeric_limits<std::size_t>::max(); ///< One past the last owned cell (max selects all).
};

/// @brief Stores one factor per reconstructed variable.
struct Componentwise {};

/// @brief Uses the smallest factor in a cell for all its variables.
struct SharedMinimum {};

/// @brief Values used to limit the correction of one variable at one point.
/// @tparam Real Arithmetic type of the bounds and increment.
template <class Real>
struct LimiterContext {
    std::size_t cell;       ///< Local index of the owned cell whose reconstruction is being limited.
    std::size_t component;  ///< Zero-based index of the variable in the value pack.
    Real value;             ///< Value of this component in the base cell.
    Real minimum;           ///< Smallest value of this component across the base cell and stencil samples.
    Real maximum;           ///< Largest value of this component across the base cell and stencil samples.
    Real increment;         ///< Unlimited correction to add to the base cell value at the check point.
};

} // namespace krona::numerics::reconstruction
