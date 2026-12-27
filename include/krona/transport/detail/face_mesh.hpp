#pragma once

#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>

#include <string>
#include <string_view>

namespace krona::transport::detail {

/// @brief Checks grouped face ranges and the face-to-cell mapping, independently of geometry.
/// @tparam Space Kokkos memory space of the borrowed mesh view.
/// @param mesh Borrowed device mesh view to validate.
/// @param label Module prefix included in error messages.
template<class Space>
void validate_face_connectivity(mesh::device::MeshView<Space> mesh, std::string_view label) {
    mpi::require(mesh.sizes.faces_grouped, std::string(label) + ": faces must be grouped");
    mpi::require(mesh.sizes.n_own >= 0 && mesh.sizes.n_cells >= mesh.sizes.n_own &&
                     mesh.sizes.n_internal_faces >= 0 &&
                     mesh.sizes.n_internal_faces <= mesh.sizes.n_inner_faces &&
                     mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                     mesh.has(mesh::device::MeshData::FaceCells),
                 std::string(label) + ": attach face connectivity with valid face and cell counts");
}

/// @brief Checks the connectivity and geometry required to evaluate fluxes at faces.
/// @tparam Space Kokkos memory space of the borrowed mesh view.
/// @param mesh Borrowed device mesh view to validate.
/// @param label Module prefix included in error messages.
template<class Space>
void validate_face_mesh(mesh::device::MeshView<Space> mesh, std::string_view label) {
    validate_face_connectivity(mesh, label);
    mpi::require(mesh.has(mesh::device::MeshData::Geometry),
                 std::string(label) + ": attach cell and face geometry");
}

/// @brief Validates that `CellFaces` adjacency matches `mesh` whenever the caller requires it.
/// @tparam Space Kokkos memory space of the borrowed mesh and connectivity views.
/// @param mesh Primary compute mesh view.
/// @param connectivity Auxiliary cell-to-face connectivity view.
/// @param required True when `CellFaces` must be present on this rank.
/// @param label Module prefix included in error messages.
template<class Space>
void validate_cell_faces(mesh::device::MeshView<Space> mesh,
                         mesh::device::AuxConnectivityView<Space> connectivity,
                         bool required, std::string_view label) {
    if (!required) return;
    const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
    mpi::require(connectivity.has_cell_faces() && connectivity.n_faces == mesh.sizes.n_faces &&
                     connectivity.n_cells_own == mesh.sizes.n_own &&
                     connectivity.cell_faces_offsets.extent(0) == owned + 1,
                 std::string(label) + ": attach CellFaces adjacency for the compute mesh");
}

} // namespace krona::transport::detail
