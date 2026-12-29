#pragma once

#include <krona/transport/detail/views.hpp>

namespace krona::transport::balance {

/// @brief A source and its slope at the same value of the unknown.
/// @tparam Real Arithmetic type of the two samples.
template<class Real = ComputeReal>
struct LinearizedSource {
    Real value;          ///< Source per unit volume at the current iterate.
    Real derivative = 0; ///< Change per unit of the unknown. Use zero to keep the source explicit.
};

/// @brief Supplies the same source per unit volume to every owned cell.
/// @tparam Real Floating-point type used to store the source density.
template<class Real = ComputeReal>
struct UniformSource {
    Real value = 0; ///< Source density. Positive values increase the right-hand side.

    /// @brief Returns the constant for any local cell index.
    /// @return Uniform source density `value`.
    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t) const { return value; }
};

/// @brief Reads a source per unit volume from an existing cell field.
/// @tparam View Rank-one Kokkos view indexed by local cell ID, with at least one entry per owned cell.
template<class View>
struct CellSource {
    static_assert(Kokkos::is_view<View>::value && View::rank == 1);
    View values; ///< Source densities accessible from the caller's execution space.

    /// @brief Reads the source density at the given owned cell.
    /// @param cell Local index of the owned cell.
    /// @return Source density stored at `values(cell)`.
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const { return values(cell); }

    /// @brief Validates the borrowed field before kernel submission.
    /// @tparam Exec Execution space reading the field.
    /// @param count Number of owned cells.
    template<class Exec>
    void validate(std::size_t count) const {
        transport::detail::validate_view<Exec>(values, count);
    }
};

} // namespace krona::transport::balance
