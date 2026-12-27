#pragma once

#include <krona/mesh/device/detail/validation/common.hpp>
#include <krona/mesh/device/aux_view.hpp>

namespace krona::mesh::device::validation {

/// @brief Checks selected geometry and auxiliary metrics for each cell, including MPI ghosts.
/// @tparam Data Base mesh groups; `CellGeometry` checks finite centroids and positive volume.
/// @tparam Geometry Auxiliary metric groups to check (`WallDistance`, `CellSecondMoments`).
/// @tparam Space Kokkos memory space of the mesh and geometry views.
/// @details Run over `[0, n_cells)` after host shape validation succeeds.
template <MeshData Data, AuxGeomType Geometry, class Space>
struct ValidateCells {
    MeshView<Space> mesh;             ///< Base mesh view supplying cell centroids and volumes.
    AuxGeometryView<Space> geometry;  ///< Auxiliary geometry view supplying wall distances and second moments.

    /// @brief Validates cell `c` across all selected cell-based data groups.
    /// @param c Local cell index in `[0, n_cells)`.
    /// @param bad Reduction counter incremented by `1` if any selected check fails for cell `c`.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t c, std::size_t& bad) const {
        bool valid = true;
        if constexpr (has(Data, MeshData::CellGeometry)) {
            const auto& g = mesh.geometry;
            valid &= detail::positive(g.cell_volume(c)) &&
                     detail::finite3(g.cell_centroid_x(c), g.cell_centroid_y(c), g.cell_centroid_z(c));
        }

        if constexpr (has(Geometry, AuxGeomType::WallDistance)) {
            const GeometryReal d = geometry.cell_wall_dist(c);
            // A cell that cannot reach a wall has distance +infinity.
            valid &= d >= 0 && (Kokkos::isfinite(d) || d == std::numeric_limits<GeometryReal>::infinity());
        }

        if constexpr (has(Geometry, AuxGeomType::CellSecondMoments)) {
            const auto& m = geometry.cell_second_moments(c);
            valid &= detail::finite3(m.xx, m.yy, m.zz) && detail::finite3(m.xy, m.xz, m.yz) &&
                     m.xx >= 0 && m.yy >= 0 && m.zz >= 0;
        }

        if (!valid)
            ++bad;
    }
};

/// @brief Checks that all three Cartesian coordinates of each node are finite.
/// @tparam Data Base mesh groups; checks run when `NodeCoordinates` is selected.
/// @tparam Space Kokkos memory space of the mesh view.
template <MeshData Data, class Space>
struct ValidateNodes {
    MeshView<Space> mesh; ///< Base mesh view supplying node coordinate arrays.

    /// @brief Validates coordinates for node `n`.
    /// @param n Local node index in `[0, n_nodes)`.
    /// @param bad Reduction counter incremented by `1` if any coordinate of node `n` is nonfinite.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t n, std::size_t& bad) const {
        if constexpr (has(Data, MeshData::NodeCoordinates))
            if (!detail::finite3(mesh.geometry.node_x(n), mesh.geometry.node_y(n), mesh.geometry.node_z(n)))
                ++bad;
    }
};

} // namespace krona::mesh::device::validation
