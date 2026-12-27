#pragma once

#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mesh/aux_types.hpp>

namespace krona::mesh::device {

namespace detail {

/// @brief Groups optional CSR descriptors for local cell and node stencils.
/// @tparam Space Kokkos memory space of the adjacency arrays.
/// @tparam Owning True for managed buffers owned by storage, false for borrowed read-only views.
template <class Space, bool Owning>
struct AuxConnectivityArrays {
    using memory_space = Space;                                     ///< Kokkos memory space holding the attached arrays.

    AuxConnType active_mask = AuxConnType::None;                    ///< Bitmask of attached auxiliary connectivity groups.
    LocalIndex n_faces = 0, n_cells_own = 0, n_nodes_own = 0;       ///< Snapshot face, owned-cell, and owned-used-node counts.

    // Cell-based CSR rows cover owned cells [0, n_cells_own); neighbour entries may be ghosts.
    MeshArray<std::size_t, Space, Owning> cell_faces_offsets;       ///< CSR row offsets into `cell_faces` (`extent == n_cells_own + 1`).
    MeshArray<LocalIndex, Space, Owning> cell_faces;                ///< Incident local face IDs per owned cell, strictly increasing per row.
    MeshArray<std::size_t, Space, Owning> cell_cells_face_offsets;  ///< CSR row offsets into `cell_cells_face` (`extent == n_cells_own + 1`).
    MeshArray<LocalIndex, Space, Owning> cell_cells_face;           ///< Face-neighbour cell IDs, sorted nondecreasingly (one entry per shared face).
    MeshArray<std::size_t, Space, Owning> node_cells_offsets;       ///< CSR row offsets into `node_cells` (`extent == n_nodes_own + 1`).
    MeshArray<LocalIndex, Space, Owning> node_cells;                ///< Incident owned or ghost cell IDs per owned-used node, strictly increasing per row.
    MeshArray<std::size_t, Space, Owning> node_faces_offsets;       ///< CSR row offsets into `node_faces` (`extent == n_nodes_own + 1`).
    MeshArray<LocalIndex, Space, Owning> node_faces;                ///< Incident local face IDs per owned-used node, strictly increasing per row.
    MeshArray<std::size_t, Space, Owning> cell_cells_node_offsets;  ///< CSR row offsets into `cell_cells_node` (`extent == n_cells_own + 1`).
    MeshArray<LocalIndex, Space, Owning> cell_cells_node;           ///< Unique local vertex-neighbour cell IDs, strictly increasing per row.

    /// @brief Reports whether every requested connectivity group is attached.
    /// @param flags One or more `AuxConnType` flags combined with `|`.
    /// @return True when all bits in `flags` are present in `active_mask`.
    KOKKOS_INLINE_FUNCTION bool has(AuxConnType flags) const noexcept {
        const std::uint64_t bits = static_cast<std::uint64_t>(flags);
        return (static_cast<std::uint64_t>(active_mask) & bits) == bits;
    }

    /// @brief Reports whether owned-cell-to-face rows are attached.
    /// @return True when `AuxConnType::CellFaces` is present.
    KOKKOS_INLINE_FUNCTION bool has_cell_faces() const noexcept { return has(AuxConnType::CellFaces); }
    /// @brief Reports whether owned-cell face-neighbour rows are attached.
    /// @return True when `AuxConnType::CellCellsByFace` is present.
    KOKKOS_INLINE_FUNCTION bool has_cell_cells_face() const noexcept {
        return has(AuxConnType::CellCellsByFace);
    }
    /// @brief Reports whether owned-used-node-to-cell rows are attached.
    /// @return True when `AuxConnType::NodeCells` is present.
    KOKKOS_INLINE_FUNCTION bool has_node_cells() const noexcept { return has(AuxConnType::NodeCells); }
    /// @brief Reports whether owned-used-node-to-face rows are attached.
    /// @return True when `AuxConnType::NodeFaces` is present.
    KOKKOS_INLINE_FUNCTION bool has_node_faces() const noexcept { return has(AuxConnType::NodeFaces); }
    /// @brief Reports whether unique local vertex-neighbour rows are attached.
    /// @return True when `AuxConnType::CellCellsByNode` is present.
    KOKKOS_INLINE_FUNCTION bool has_cell_cells_node() const noexcept {
        return has(AuxConnType::CellCellsByNode);
    }
};

/// @brief Groups optional cached face metrics and cell geometry fields.
/// @tparam Space Kokkos memory space of the geometry arrays.
/// @tparam Owning True for managed buffers owned by storage, false for borrowed read-only views.
template <class Space, bool Owning>
struct AuxGeometryArrays {
    using memory_space = Space;                                        ///< Kokkos memory space holding the attached arrays.

    AuxGeomType active_mask = AuxGeomType::None;                       ///< Bitmask of attached auxiliary geometry groups.
    LocalIndex n_faces = 0, n_cells = 0;                               ///< Snapshot local face count and cell count (including ghosts).

    // Face metrics (`extent == n_faces`); displacement d is C_neigh - C_owner inside and F - C_owner at boundaries.
    MeshArray<GeometryReal, Space, Owning> face_cell_dist;             ///< Magnitude `|d|` of the centre-to-neighbour or owner-to-face displacement.
    MeshArray<GeometryReal, Space, Owning> face_cell_dist_x;           ///< x-component of the displacement vector `d`.
    MeshArray<GeometryReal, Space, Owning> face_cell_dist_y;           ///< y-component of the displacement vector `d`.
    MeshArray<GeometryReal, Space, Owning> face_cell_dist_z;           ///< z-component of the displacement vector `d`.
    MeshArray<GeometryReal, Space, Owning> face_cell_dist_inv;         ///< Reciprocal displacement magnitude `1 / |d|`.
    MeshArray<GeometryReal, Space, Owning> face_interp_weight;         ///< Owner-side weight `w` in `[0, 1]` (`0` on boundary faces).
    MeshArray<GeometryReal, Space, Owning> face_non_ortho_x;           ///< x-component of the over-relaxed nonorthogonal area correction `T`.
    MeshArray<GeometryReal, Space, Owning> face_non_ortho_y;           ///< y-component of the over-relaxed nonorthogonal area correction `T`.
    MeshArray<GeometryReal, Space, Owning> face_non_ortho_z;           ///< z-component of the over-relaxed nonorthogonal area correction `T`.
    MeshArray<GeometryReal, Space, Owning> face_normal_dist;           ///< Normal projection `dn = dot(d, n)` along the outward unit normal.
    MeshArray<GeometryReal, Space, Owning> face_normal_dist_inv;       ///< Reciprocal normal projection `1 / dn`.
    MeshArray<GeometryReal, Space, Owning> face_area_over_normal_dist; ///< Ratio `area / dn` used in orthogonal diffusion conductance.

    // Cell metrics (`extent == n_cells`, owned and ghost cells in mesh order).
    MeshArray<GeometryReal, Space, Owning> cell_wall_dist;             ///< Approximate graph distance to wall patches (`+inf` when unreachable).
    MeshArray<CellSecondMoment, Space, Owning> cell_second_moments;    ///< Volume-averaged central second-moment tensors about cell centroids.

    /// @brief Reports whether every requested geometry group is attached.
    /// @param flags One or more `AuxGeomType` flags combined with `|`.
    /// @return True when all bits in `flags` are present in `active_mask`.
    KOKKOS_INLINE_FUNCTION bool has(AuxGeomType flags) const noexcept {
        const std::uint64_t bits = static_cast<std::uint64_t>(flags);
        return (static_cast<std::uint64_t>(active_mask) & bits) == bits;
    }
    /// @brief Reports whether centre-separation magnitudes are attached.
    /// @return True when `AuxGeomType::FaceCellDistance` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_cell_dist() const noexcept {
        return has(AuxGeomType::FaceCellDistance);
    }
    /// @brief Reports whether centre-displacement vector components are attached.
    /// @return True when `AuxGeomType::FaceCellDistanceVector` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_cell_dist_vector() const noexcept {
        return has(AuxGeomType::FaceCellDistanceVector);
    }
    /// @brief Reports whether reciprocal centre separations are attached.
    /// @return True when `AuxGeomType::FaceCellDistanceInv` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_cell_dist_inv() const noexcept {
        return has(AuxGeomType::FaceCellDistanceInv);
    }
    /// @brief Reports whether owner-side interpolation weights are attached.
    /// @return True when `AuxGeomType::FaceInterpolationWeights` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_interp_weights() const noexcept {
        return has(AuxGeomType::FaceInterpolationWeights);
    }
    /// @brief Reports whether nonorthogonal area correction vectors are attached.
    /// @return True when `AuxGeomType::FaceNonOrthogonalityVector` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_non_ortho() const noexcept {
        return has(AuxGeomType::FaceNonOrthogonalityVector);
    }
    /// @brief Reports whether normal centre separations are attached.
    /// @return True when `AuxGeomType::FaceNormalDistance` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_normal_dist() const noexcept {
        return has(AuxGeomType::FaceNormalDistance);
    }
    /// @brief Reports whether reciprocal normal separations are attached.
    /// @return True when `AuxGeomType::FaceNormalDistanceInv` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_normal_dist_inv() const noexcept {
        return has(AuxGeomType::FaceNormalDistanceInv);
    }
    /// @brief Reports whether `area / dn` ratios are attached.
    /// @return True when `AuxGeomType::FaceAreaOverNormalDistance` is present.
    KOKKOS_INLINE_FUNCTION bool has_face_area_over_normal_dist() const noexcept {
        return has(AuxGeomType::FaceAreaOverNormalDistance);
    }
    /// @brief Reports whether the collective graph wall-distance field is attached.
    /// @return True when `AuxGeomType::WallDistance` is present.
    KOKKOS_INLINE_FUNCTION bool has_wall_dist() const noexcept { return has(AuxGeomType::WallDistance); }
    /// @brief Reports whether volume-averaged cell second moments are attached.
    /// @return True when `AuxGeomType::CellSecondMoments` is present.
    KOKKOS_INLINE_FUNCTION bool has_cell_second_moments() const noexcept {
        return has(AuxGeomType::CellSecondMoments);
    }
};

} // namespace detail

/// @brief Read-only view of auxiliary adjacency arrays, passed separately from `MeshView`.
/// @tparam Space Kokkos memory space of the arrays. Defaults to `execution::MemorySpace`.
template <class Space = execution::MemorySpace>
using AuxConnectivityView = detail::AuxConnectivityArrays<Space, false>;

/// @brief Read-only view of auxiliary geometry arrays, passed separately from `MeshView`.
/// @tparam Space Kokkos memory space of the arrays. Defaults to `execution::MemorySpace`.
template <class Space = execution::MemorySpace>
using AuxGeometryView = detail::AuxGeometryArrays<Space, false>;

} // namespace krona::mesh::device
