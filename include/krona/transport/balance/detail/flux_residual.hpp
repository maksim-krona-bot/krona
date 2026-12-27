#pragma once

#include <krona/transport/balance/detail/cell_faces.hpp>
#include <krona/transport/detail/checked_add.hpp>

#include <type_traits>

namespace krona::transport::balance {

/// @brief Omits the volumetric rate term and its volume read.
struct NoCellRate {};

namespace detail {

/// @brief Gathers `-sum(q) - V_P * rate` into the residual for one owned cell.
/// @tparam Space Memory space of the borrowed mesh and adjacency views.
/// @tparam Real Floating-point type used to evaluate the volumetric rate.
/// @tparam RhsView Writable rank-one owned-cell RHS view.
/// @tparam FluxView Readable rank-one face integrated flux view (`extent >= n_faces`).
/// @tparam CellRate `NoCellRate` or cell-callable `rate(std::size_t cell)`.
/// @tparam Flags Writable device flags containing `BadSystem`.
template<class Space, class Real, class RhsView, class FluxView, class CellRate, class Flags>
struct AddFluxResidual {
    mesh::device::MeshView<Space> mesh;             ///< Primary mesh connectivity and cell volumes.
    mesh::device::AuxConnectivityView<Space> conn;  ///< Cell-to-face incidence rows for owned cells.
    RhsView rhs;                                    ///< Initialized owned-cell residual.
    FluxView flux;                                  ///< Signed face integrated fluxes `q`.
    CellRate cell_rate;                             ///< Optional `rate` cell provider.
    Flags flags;                                    ///< Diagnostics for the open assembly batch.

    /// @brief Adds the negative net outward face flux (and optional `-V_P * rate`) for `cell`.
    /// @param cell Local index of an owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        using SumReal = std::common_type_t<Real, AccumulationReal,
            typename FluxView::non_const_value_type, typename RhsView::non_const_value_type>;
        const std::size_t i = static_cast<std::size_t>(cell);
        SumReal divergence = SumReal{0};

        const bool valid = visit_cell_faces(mesh, conn, cell, [&](std::size_t face, bool owner, bool) {
            const SumReal q = static_cast<SumReal>(flux(face));
            if (!Kokkos::isfinite(q)) return false;
            divergence += owner ? q : -q;
            return true;
        });
        if (!valid) {
            flags.set(Flags::slot_type::BadSystem);
            return;
        }

        SumReal contribution = -divergence;
        if constexpr (!std::is_same_v<std::remove_cvref_t<CellRate>, NoCellRate>) {
            const Real volume = static_cast<Real>(mesh.geometry.cell_volume(i));
            const Real rate = static_cast<Real>(cell_rate(i));
            if (!Kokkos::isfinite(volume) || !(volume > Real{0}) || !Kokkos::isfinite(rate)) {
                flags.set(Flags::slot_type::BadSystem);
                return;
            }
            contribution -= static_cast<SumReal>(volume) * static_cast<SumReal>(rate);
        }
        transport::detail::add_checked(rhs, i, contribution, flags);
    }
};

} // namespace detail
} // namespace krona::transport::balance
