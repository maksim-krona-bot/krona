#pragma once

#include <krona/transport/detail/face_mesh.hpp>

namespace krona::transport::balance::detail {

/// @brief Checks the local incidence row and visits each face in mesh order.
/// @tparam Space Device memory space of the connectivity.
/// @tparam Visit Callable taking a face index, owner-side flag and inner-face flag.
/// @param mesh Grouped mesh with face owners and neighbours.
/// @param conn Complete cell-to-face rows for owned cells.
/// @param cell Owned cell whose balance is being assembled.
/// @param visit Returns false to stop on an invalid contribution.
/// @return True if both the incidence row and every contribution were valid.
template<class Space, class Visit>
KOKKOS_INLINE_FUNCTION bool visit_cell_faces(const mesh::device::MeshView<Space>& mesh,
                                             const mesh::device::AuxConnectivityView<Space>& conn,
                                             LocalIndex cell, const Visit& visit) {
    const auto i = static_cast<std::size_t>(cell);
    const auto begin = conn.cell_faces_offsets(i);
    const auto end = conn.cell_faces_offsets(i + 1);
    if (begin > end || end > conn.cell_faces.extent(0)) return false;
    for (auto k = begin; k < end; ++k) {
        const LocalIndex face = conn.cell_faces(k);
        if (face < 0 || face >= mesh.sizes.n_faces) return false;
        const auto f = static_cast<std::size_t>(face);
        const bool owner = mesh.connectivity.face_owner(f) == cell;
        const bool inner = face < mesh.sizes.n_inner_faces;
        // Only internal faces have a second owned row and a neighbour entry.
        if (!owner && (face >= mesh.sizes.n_internal_faces || mesh.connectivity.face_neigh(f) != cell)) return false;
        if (!visit(f, owner, inner)) return false;
    }
    return true;
}

} // namespace krona::transport::balance::detail
