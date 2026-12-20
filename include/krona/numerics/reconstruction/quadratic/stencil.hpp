#pragma once

#include <krona/config.hpp>
#include <Kokkos_Array.hpp>

#include <cstddef>
#include <vector>

namespace krona::numerics::reconstruction {

/// @brief Degree supported by the available geometry for an owned cell.
enum class PolynomialDegree {
    Constant,  ///< Cell-average constant fallback when linear fit lacks rank.
    Linear,    ///< First-degree fit when quadratic fit lacks rank.
    Quadratic  ///< Full mean-preserving second-degree fit.
};

/// @brief Host reconstruction weights for one fixed mesh and local cell ordering.
struct QuadraticStencil {
    std::vector<std::size_t> offsets{0};           ///< One row of weighted samples per owned base cell.
    std::vector<LocalIndex> samples;               ///< Local cell index of each sample.
    std::vector<Kokkos::Array<double, 9>> weights; ///< Gradient and Hessian weights for each sample.
    std::vector<PolynomialDegree> degree;          ///< Actual degree selected for each owned cell.

    /// @brief Returns the number of owned cells represented by this stencil.
    /// @return Number of entries in degree.
    std::size_t owned_cells() const noexcept { return degree.size(); }
};

} // namespace krona::numerics::reconstruction
