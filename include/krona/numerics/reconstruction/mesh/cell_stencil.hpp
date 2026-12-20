#pragma once

#include <krona/mesh/device/aux_view.hpp>
#include <krona/numerics/reconstruction/limiter_points.hpp>

namespace krona::numerics::reconstruction {

/// @brief Provides sample indices and evaluation points for each owned cell.
/// @tparam Space Memory space holding the mesh connectivity and the owned cell-to-face rows.
/// @details sample() returns the index of a face neighbour or a stored boundary-face value.
/// point() identifies the face centroid and the side belonging to the cell. This is the first-ring mesh adapter.
/// Another adapter can supply wider bounds or return more than one FaceCheckPoint per incident face without
/// changing the limiter kernel. incident_ and offsets_ store the CellFaces connectivity CSR.
template <class Space>
class MeshCellStencil {
    template <class T>
    using Array = Kokkos::View<const T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    Array<LocalIndex> owners_, neighbours_, incident_; ///< Face owner/neighbour IDs and CSR incident face IDs.
    Array<std::size_t> offsets_;                       ///< CSR row offsets indexed by owned cell ID.
    std::size_t owned_, cells_, inner_, faces_;        ///< Owned cell, total cell, inner face and total face counts.

public:
    using memory_space = Space;

    /// @brief Borrows connectivity and owned incident rows from the same validated mesh.
    /// @param mesh Base mesh view providing sizes and face-to-cell connectivity.
    /// @param aux Auxiliary connectivity view providing CellFaces CSR.
    MeshCellStencil(mesh::device::MeshView<Space> mesh, mesh::device::AuxConnectivityView<Space> aux)
        : owners_(mesh.connectivity.face_owner), neighbours_(mesh.connectivity.face_neigh),
          incident_(aux.cell_faces), offsets_(aux.cell_faces_offsets),
          owned_(static_cast<std::size_t>(mesh.sizes.n_own)), cells_(static_cast<std::size_t>(mesh.sizes.n_cells)),
          inner_(static_cast<std::size_t>(mesh.sizes.n_inner_faces)), faces_(static_cast<std::size_t>(mesh.sizes.n_faces)) {
        const auto& sizes = mesh.sizes;
        mpi::require(sizes.faces_grouped && mesh.has(mesh::device::MeshData::FaceCells) && aux.has_cell_faces() &&
                     sizes.n_own >= 0 && sizes.n_cells >= sizes.n_own &&
                     sizes.n_inner_faces >= 0 && sizes.n_faces >= sizes.n_inner_faces &&
                     aux.n_cells_own == sizes.n_own && aux.n_faces == sizes.n_faces &&
                     offsets_.extent(0) == owned_ + 1 &&
                     owners_.extent(0) >= faces_ && neighbours_.extent(0) >= faces_,
                     "Reconstruction: incompatible limiter cell stencil");
    }

    /// @brief Returns the number of owned cells covered by this stencil.
    /// @return Owned cell count.
    KOKKOS_INLINE_FUNCTION std::size_t owned_cells() const { return owned_; }

    /// @brief Extent covering real cells followed by boundary samples in physical-face order.
    /// @return Required extended value-field length (cells + boundary faces).
    KOKKOS_INLINE_FUNCTION std::size_t required_value_entries() const { return cells_ + (faces_ - inner_); }

    /// @brief Returns the number of incident faces supplying bounds samples for cell.
    /// @param cell Local owned cell index.
    /// @return Length of the cell's CSR row.
    KOKKOS_INLINE_FUNCTION std::size_t sample_count(std::size_t cell) const {
        return offsets_(cell + 1) - offsets_(cell);
    }

    /// @brief Returns the number of check points for cell (matches sample_count).
    /// @param cell Local owned cell index.
    /// @return Length of the cell's CSR row.
    KOKKOS_INLINE_FUNCTION std::size_t point_count(std::size_t cell) const { return sample_count(cell); }

    /// @brief Returns the opposite cell or the physical-face sample in this row slot.
    /// @param cell Local owned cell index.
    /// @param slot Zero-based slot inside the cell's incident face row.
    /// @return Extended value index of the neighbour cell or boundary face.
    KOKKOS_INLINE_FUNCTION std::size_t sample(std::size_t cell, std::size_t slot) const {
        const auto face = face_index(cell, slot);
        if (face >= inner_) return cells_ + (face - inner_);
        const std::size_t owner = static_cast<std::size_t>(owners_(face));
        return owner == cell ? static_cast<std::size_t>(neighbours_(face)) : owner;
    }

    /// @brief Returns the face centroid and orientation for the trace based in cell.
    /// @param cell Local owned cell index.
    /// @param slot Zero-based slot inside the cell's incident face row.
    /// @return FaceCheckPoint locating the centroid and side belonging to cell.
    KOKKOS_INLINE_FUNCTION FaceCheckPoint<> point(std::size_t cell, std::size_t slot) const {
        const auto face = face_index(cell, slot);
        return {{face}, face >= inner_,
                static_cast<std::size_t>(owners_(face)) == cell ? FaceSide::Owner : FaceSide::Neighbour};
    }

private:
    /// @brief Reads the local face ID at slot inside cell's CSR row.
    /// @param cell Local owned cell index.
    /// @param slot Zero-based slot inside the cell's incident face row.
    /// @return Local mesh face ID.
    KOKKOS_INLINE_FUNCTION std::size_t face_index(std::size_t cell, std::size_t slot) const {
        return static_cast<std::size_t>(incident_(offsets_(cell) + slot));
    }
};

} // namespace krona::numerics::reconstruction
