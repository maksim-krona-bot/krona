#pragma once

#include <krona/transport/detail/checked_add.hpp>
#include <krona/transport/balance/status.hpp>

namespace krona::transport::balance::detail {

/// @brief Integrates one cell's source and adds it to that cell's output entry.
/// @tparam Real Floating-point type used to multiply source density by cell volume.
/// @tparam Volumes View of cell volumes indexed by local cell ID.
/// @tparam Output Writable view of RHS or residual entries.
/// @tparam Source Device-callable source taking a local cell index.
/// @tparam Flags Writable device view of assembly flags.
template<class Real, class Volumes, class Output, class Source, class Flags>
struct AddSource {
    Volumes volumes; ///< Borrowed cell volumes indexed by owned cell ID.
    Output output;   ///< Initialized owned RHS or residual to increment.
    Source source;   ///< Device-callable source density provider.
    Flags flags;     ///< Device diagnostics for the open assembly batch.

    /// @brief Adds the source contribution for the owned cell handled by this thread.
    /// @param i Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        const Real value = static_cast<Real>(source(i));
        if (!Kokkos::isfinite(value)) {
            flags.set(BadSource);
            return;
        }
        const Real volume = static_cast<Real>(volumes(i));
        if (!Kokkos::isfinite(volume) || !(volume > Real{0})) {
            flags.set(BadSystem);
            return;
        }
        // Convert the per-volume source to a cell total. Each thread owns one output entry.
        transport::detail::add_checked(output, i, value * volume, flags);
    }
};

} // namespace krona::transport::balance::detail
