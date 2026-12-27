#pragma once

#include <krona/transport/assembly/detail/accumulate.hpp>
#include <krona/transport/balance/diagnostic_group.hpp>

namespace krona::transport::balance::detail {

/// @brief Adds the negative derivative of an integrated source to each owned diagonal block.
/// @tparam Real Arithmetic type used for cell volume.
/// @tparam Volumes Readable volume view.
/// @tparam Target Selected equation and variable ranges, plus the diagonal map.
/// @tparam Derivative Cell provider of a small source derivative matrix.
/// @tparam Flags Device flags for the balance group.
template<class Real, class Volumes, class Target, class Derivative, class Flags>
struct AddSourceJacobian {
    Volumes volumes;       ///< Positive cell volumes.
    Target target;         ///< Borrowed destination and mesh-to-matrix map.
    Derivative derivative; ///< Local derivative of source density in the selected variables.
    Flags flags;           ///< Diagnostics for the open batch.

    /// @brief Adds -V times the source derivative for one cell.
    /// @param cell Local owned-cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const Real volume = static_cast<Real>(volumes(cell));
        if (!Kokkos::isfinite(volume) || !(volume > Real{0})) {
            flags.set(BadSystem);
            return;
        }
        const auto block = derivative(cell);
        for (std::size_t k = 0; k < block.values.size(); ++k) {
            if (!Kokkos::isfinite(block.values[k])) {
                flags.set(BadSource);
                return;
            }
        }
        if (!assembly::detail::add_block(target.blocks, target.entries.diagonal(cell), block, -volume))
            flags.set(BadSystem);
    }
};

} // namespace krona::transport::balance::detail
