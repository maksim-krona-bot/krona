#pragma once

#include <krona/transport/detail/checked_add.hpp>
#include <krona/transport/balance/status.hpp>

namespace krona::transport::balance::detail {

/// @brief Integrates one cell's source and adds it to that cell's output entry.
/// @tparam Real Floating-point type used to multiply source density by cell volume.
/// @tparam Volumes View of cell volumes indexed by local cell ID.
/// @tparam Output A writable RHS view or a scalar system for an increment solve.
/// @tparam Source Device-callable source taking a local cell index.
/// @tparam Flags Writable device view of assembly flags.
/// @tparam Linearized Also add the source derivative to the diagonal.
template<class Real, class Volumes, class Output, class Source, class Flags, bool Linearized = false>
struct AddSource {
    Volumes volumes; ///< Borrowed cell volumes indexed by owned cell ID.
    Output output;   ///< Output view or scalar system.
    Source source;   ///< Device-callable source density provider.
    Flags flags;     ///< Device diagnostics for the open assembly batch.

    /// @brief Adds the source contribution for the owned cell handled by this thread.
    /// @param i Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        const Real volume = static_cast<Real>(volumes(i));
        if (!Kokkos::isfinite(volume) || !(volume > Real{0})) {
            flags.set(BadSystem);
            return;
        }
        const auto sample = source(i);
        if constexpr (Linearized) {
            const Real value = static_cast<Real>(sample.value);
            const Real slope = static_cast<Real>(sample.derivative);
            if (!Kokkos::isfinite(value) || !Kokkos::isfinite(slope)) {
                flags.set(BadSource);
                return;
            }
            const auto entry = static_cast<std::size_t>(output.entries.diagonal(i));
            if (entry >= output.values.extent(0)) {
                flags.set(BadSystem);
                return;
            }
            transport::detail::add_checked(output.values, entry, -slope * volume, flags);
            transport::detail::add_checked(output.rhs, i, value * volume, flags);
        } else {
            const Real value = static_cast<Real>(sample);
            if (!Kokkos::isfinite(value)) {
                flags.set(BadSource);
                return;
            }
            transport::detail::add_checked(output, i, value * volume, flags);
        }
    }
};

} // namespace krona::transport::balance::detail
