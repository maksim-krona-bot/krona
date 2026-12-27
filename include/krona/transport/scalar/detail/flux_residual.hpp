#pragma once

#include <krona/transport/detail/face_mesh.hpp>
#include <krona/transport/scalar/detail/checked_add.hpp>

#include <type_traits>

namespace krona::transport::scalar {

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

        const auto begin = conn.cell_faces_offsets(i);
        const auto end = conn.cell_faces_offsets(i + 1);
        if (begin > end || end > conn.cell_faces.extent(0)) {
            flags.set(Flags::slot_type::BadSystem);
            return;
        }
        for (auto k = begin; k < end; ++k) {
            const LocalIndex face = conn.cell_faces(k);
            if (face < 0 || face >= mesh.sizes.n_faces) {
                flags.set(Flags::slot_type::BadSystem);
                return;
            }
            const std::size_t f = static_cast<std::size_t>(face);
            const LocalIndex owner = mesh.connectivity.face_owner(f);
            const bool on_owner = owner == cell;
            if (!on_owner && (face >= mesh.sizes.n_inner_faces || mesh.connectivity.face_neigh(f) != cell)) {
                flags.set(Flags::slot_type::BadSystem);
                return;
            }
            const SumReal q = static_cast<SumReal>(flux(f));
            if (!Kokkos::isfinite(q)) {
                flags.set(Flags::slot_type::BadSystem);
                return;
            }
            divergence += on_owner ? q : -q;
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
        add_checked(rhs, i, contribution, flags);
    }
};

} // namespace detail
} // namespace krona::transport::scalar
