#pragma once

#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/mesh/host/mesh_part.hpp>
#include <krona/numerics/reconstruction/quadratic/host/stencil.hpp>

namespace krona::numerics::reconstruction {
namespace detail {

/// @brief Reads cell geometry from the mesh caches in the existing local order.
struct MeshPolynomialGeometry {
    const mesh::host::MeshPart& mesh;            ///< Host mesh supplying cell centroids.
    const mesh::host::MeshAuxGeometry& auxiliary; ///< Host auxiliary cache supplying cell second moments.

    /// @brief Returns the number of cells covered by the second-moment cache.
    /// @return Size of auxiliary.cell_second_moments.
    std::size_t size() const noexcept { return auxiliary.cell_second_moments.size(); }

    /// @brief Returns the centroid and second moments of one local cell.
    /// @param cell Zero-based local cell index.
    /// @return CellVolumeMoments bundling centroid and symmetric central second moments.
    CellVolumeMoments operator[](std::size_t cell) const noexcept {
        const auto& m = auxiliary.cell_second_moments[cell];
        return {{mesh.cell_centroid_x[cell], mesh.cell_centroid_y[cell], mesh.cell_centroid_z[cell]},
                {m.xx, m.yy, m.zz, m.xy, m.xz, m.yz}};
    }
};

} // namespace detail

/// @brief Builds fits for the owned cells of a mesh partition using its CellCellsByFace adjacency.
/// @param mesh Mesh with volume centroids for owned and ghost cells in local order.
/// @param adjacency Face-neighbour connectivity for the same mesh snapshot.
/// @param auxiliary Geometry with CellSecondMoments for the same mesh snapshot.
/// @param options Limits the stencil search and sets the rank tolerance.
/// @return Host QuadraticStencil for the owned cells of mesh.
/// @details Ghost cells can supply samples. The search expands through cells with neighbour rows.
[[nodiscard]] inline QuadraticStencil build_mesh_quadratic_stencil(
    const mesh::host::MeshPart& mesh, const mesh::host::MeshAuxConnectivity& adjacency,
    const mesh::host::MeshAuxGeometry& auxiliary, QuadraticStencilOptions options = {}) {
    mpi::require(mesh.n_own >= 0 && mesh.n_cells >= mesh.n_own,
                 "Polynomial mesh stencil: invalid cell counts");
    mpi::require(adjacency.has_cell_cells_face() && adjacency.n_cells_own == mesh.n_own &&
                     adjacency.n_faces == mesh.n_faces,
                 "Polynomial mesh stencil: missing or mismatched CellCellsByFace");
    const auto cells = static_cast<std::size_t>(mesh.n_cells);
    mpi::require(auxiliary.has_cell_second_moments() && auxiliary.n_cells == mesh.n_cells &&
                     auxiliary.cell_second_moments.size() == cells && mesh.cell_centroid_x.size() == cells &&
                     mesh.cell_centroid_y.size() == cells && mesh.cell_centroid_z.size() == cells,
                 "Polynomial mesh stencil: missing or mismatched cell geometry");
    return build_quadratic_stencil(detail::MeshPolynomialGeometry{mesh, auxiliary},
                                   {adjacency.cell_cells_face_offsets, adjacency.cell_cells_face},
                                   static_cast<std::size_t>(mesh.n_own), options);
}

} // namespace krona::numerics::reconstruction
