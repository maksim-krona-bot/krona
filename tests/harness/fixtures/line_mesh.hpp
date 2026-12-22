#pragma once

#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/mesh_part.hpp>
#include <krona/mpi/communicator.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace krona::test {

/// @brief Geometry and patch options for the synthetic 1D hexahedral line mesh fixture.
struct LineMeshOptions {
    bool unlabelled_walls = false; ///< When true, side faces use patch ID -1 instead of patch 2 ("sides").
    GeometryReal ly = 1;           ///< Cell extent along the Y axis.
    GeometryReal lz = 1;           ///< Cell extent along the Z axis.
    bool skew = false;             ///< When true, applies an affine shear and transforms normals/areas accordingly.
};

/// @brief Builds a partitioned line of hexahedral cells independently of production mesh generation.
/// @param comm MPI communicator supplying rank and process count metadata.
/// @param start First global cell index owned by this rank.
/// @param owned Number of owned cells on this rank.
/// @param total Global cell count across all ranks.
/// @param options Optional wall-labelling, cross-section dimensions, and affine skew settings.
/// @return Host `MeshPart` with internal, partition-interface, and boundary faces grouped in order.
inline mesh::host::MeshPart line_mesh(mpi::CommView comm, int start, int owned, int total,
                                      const LineMeshOptions& options = {}) {
    mesh::host::MeshPart m;
    m.rank = comm.rank();
    m.nprocs = comm.size();
    m.n_own = owned;
    m.faces_grouped = true;

    for (int i = 0; i < owned; ++i)
        m.cell_gid.push_back(start + i);
    if (start > 0)
        m.cell_gid.push_back(start - 1);
    if (start + owned < total)
        m.cell_gid.push_back(start + owned);

    m.n_cells = static_cast<LocalIndex>(m.cell_gid.size());
    const GeometryReal volume = options.ly * options.lz;
    for (const auto id : m.cell_gid) {
        m.cell_centroid_x.push_back(static_cast<GeometryReal>(id) + GeometryReal{0.5});
        m.cell_centroid_y.push_back(GeometryReal{0});
        m.cell_centroid_z.push_back(GeometryReal{0});
        m.cell_volume.push_back(volume);
    }

    const auto local_id = [&](GlobalIndex gid) {
        const auto it = std::find(m.cell_gid.begin(), m.cell_gid.end(), gid);
        return static_cast<LocalIndex>(it - m.cell_gid.begin());
    };
    const auto add_face = [&](LocalIndex owner, LocalIndex neighbour, mesh::PatchId patch,
                              GeometryReal x, GeometryReal y, GeometryReal z,
                              GeometryReal nx, GeometryReal ny, GeometryReal nz) {
        m.face_owner.push_back(owner);
        m.face_neigh.push_back(neighbour);
        m.face_patch.push_back(options.unlabelled_walls && patch == 2 ? mesh::PatchId{-1} : patch);
        m.face_centroid_x.push_back(x);
        m.face_centroid_y.push_back(y);
        m.face_centroid_z.push_back(z);
        m.face_normal_x.push_back(nx);
        m.face_normal_y.push_back(ny);
        m.face_normal_z.push_back(nz);
        const GeometryReal area = nx != GeometryReal{0} ? options.ly * options.lz
                                : (ny != GeometryReal{0} ? options.lz : options.ly);
        m.face_area.push_back(area);
    };

    // Owned-owned interior faces.
    for (int i = 0; i + 1 < owned; ++i) {
        add_face(static_cast<LocalIndex>(i), static_cast<LocalIndex>(i + 1), -1,
                 static_cast<GeometryReal>(start + i + 1), 0, 0, 1, 0, 0);
    }
    m.n_internal_faces = static_cast<LocalIndex>(m.face_owner.size());

    // Partition interface faces referencing ghost cells.
    if (start > 0) {
        add_face(0, local_id(start - 1), -1, static_cast<GeometryReal>(start), 0, 0, -1, 0, 0);
    }
    if (start + owned < total) {
        add_face(static_cast<LocalIndex>(owned - 1), local_id(start + owned), -1,
                 static_cast<GeometryReal>(start + owned), 0, 0, 1, 0, 0);
    }
    m.n_inner_faces = static_cast<LocalIndex>(m.face_owner.size());

    // Physical boundary faces (left, right, and four lateral walls per cell).
    if (start == 0 && owned > 0)
        add_face(0, -1, 0, 0, 0, 0, -1, 0, 0);
    if (start + owned == total && owned > 0)
        add_face(static_cast<LocalIndex>(owned - 1), -1, 1, static_cast<GeometryReal>(total), 0, 0, 1, 0, 0);

    const GeometryReal half_y = GeometryReal{0.5} * options.ly;
    const GeometryReal half_z = GeometryReal{0.5} * options.lz;
    for (int i = 0; i < owned; ++i) {
        const GeometryReal x = static_cast<GeometryReal>(start + i) + GeometryReal{0.5};
        const auto cell = static_cast<LocalIndex>(i);
        add_face(cell, -1, 2, x, -half_y, 0, 0, -1, 0);
        add_face(cell, -1, 2, x,  half_y, 0, 0,  1, 0);
        add_face(cell, -1, 2, x, 0, -half_z, 0, 0, -1);
        add_face(cell, -1, 2, x, 0,  half_z, 0, 0,  1);
    }

    // Apply affine skew and transform face normals/areas consistently via the inverse transpose.
    if (options.skew) {
        constexpr GeometryReal kShearXY{0.2};
        constexpr GeometryReal kShearYZ{0.3};
        constexpr GeometryReal kShearXZ{0.06};
        for (std::size_t i = 0; i < m.cell_centroid_x.size(); ++i) {
            m.cell_centroid_x[i] += kShearXY * m.cell_centroid_y[i];
            m.cell_centroid_y[i] += kShearYZ * m.cell_centroid_z[i];
        }
        for (std::size_t f = 0; f < m.face_owner.size(); ++f) {
            m.face_centroid_x[f] += kShearXY * m.face_centroid_y[f];
            m.face_centroid_y[f] += kShearYZ * m.face_centroid_z[f];
            const GeometryReal nx = m.face_normal_x[f];
            const GeometryReal ny = m.face_normal_y[f] - kShearXY * nx;
            const GeometryReal nz = m.face_normal_z[f] - kShearYZ * m.face_normal_y[f] + kShearXZ * nx;
            const GeometryReal length = std::sqrt(nx * nx + ny * ny + nz * nz);
            m.face_normal_x[f] = nx / length;
            m.face_normal_y[f] = ny / length;
            m.face_normal_z[f] = nz / length;
            m.face_area[f] *= length;
        }
    }

    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_cells_g = static_cast<std::uint64_t>(total);
    m.n_faces_g = static_cast<std::uint64_t>(total == 0 ? 0 : 5 * total + 1);
    m.n_bfaces_g = static_cast<std::uint64_t>(total == 0 ? 0 : 4 * total + 2);
    m.n_labeled_bfaces_g = options.unlabelled_walls ? std::uint64_t{2} : m.n_bfaces_g;
    m.patches.resize(3);
    m.patches[0].name = "left";
    m.patches[1].name = "right";
    m.patches[2].name = "sides";
    return m;
}

/// @brief Builds owned-cell-to-face incidence lists independently of the production builder.
/// @param m Host mesh part providing face owner/neighbour IDs and counts.
/// @return Auxiliary connectivity populated with `AuxConnType::CellFaces`.
inline mesh::host::MeshAuxConnectivity line_incidence(const mesh::host::MeshPart& m) {
    mesh::host::MeshAuxConnectivity c;
    c.active_mask = mesh::AuxConnType::CellFaces;
    c.n_faces = m.n_faces;
    c.n_cells_own = m.n_own;
    c.n_nodes_own = m.n_nodes_own;
    c.cell_faces_offsets.push_back(0);
    for (LocalIndex cell = 0; cell < m.n_own; ++cell) {
        for (LocalIndex f = 0; f < m.n_faces; ++f) {
            const auto idx = static_cast<std::size_t>(f);
            if (m.face_owner[idx] == cell || m.face_neigh[idx] == cell)
                c.cell_faces.push_back(f);
        }
        c.cell_faces_offsets.push_back(c.cell_faces.size());
    }
    return c;
}

} // namespace krona::test
