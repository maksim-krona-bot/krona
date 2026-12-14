#pragma once

#include <krona/io/hdf5/detail/collective.hpp>
#include <krona/mesh/host/mesh_part.hpp>

#include <limits>

namespace krona::io::solver_mesh::detail {

using hdf5::detail::U64;

inline constexpr U64 magic = 0x4b524f4e414d4553ULL; ///< File signature identifying a KRONA solver mesh.
inline constexpr U64 version = 2;                   ///< Version of the on-disk mesh schema.
inline constexpr std::size_t header_size = 16;      ///< Number of UInt64 entries in /meta/header.

/// @brief Columns in /partition/directory that give the lengths of one block's dataset slices.
enum Category : std::size_t {
    cells,          ///< Number of cells, including owned and ghost cells.
    cell_indices,   ///< Number of node indices in the cell connectivity array.
    nodes,          ///< Number of local nodes referenced by owned or ghost cells.
    faces,          ///< Number of local faces, including coupled and boundary faces.
    face_indices,   ///< Number of node indices in the face connectivity array.
    peers,          ///< Number of neighboring ranks in the halo plan.
    send_indices,   ///< Number of owned-cell indices in the halo send list.
    recv_indices,   ///< Number of ghost-cell indices in the halo receive list.
    patch_indices,  ///< Number of face indices in the patch connectivity array.
    cell_offsets,   ///< Length of the cell-to-node CSR offsets array, including its final offset.
    face_offsets,   ///< Length of the face-to-node CSR offsets array, including its final offset.
    peer_offsets,   ///< Length of each halo CSR offsets array, including its final offset.
    patch_offsets,  ///< Length of the patch-to-face CSR offsets array, including its final offset.
    category_count  ///< Number of slice-length columns and index of the first local metadata column.
};
inline constexpr std::size_t row_size = category_count + 6; ///< Total number of UInt64 columns per block.

/// @brief Per-block metadata columns that follow the slice lengths in /partition/directory.
enum LocalField : std::size_t {
    owned = category_count, ///< Number of cells owned by the block.
    owned_nodes,            ///< Number of local nodes used by at least one owned cell.
    internal_faces,         ///< Number of faces between two owned cells.
    inner_faces,            ///< Number of owned-owned and owned-ghost faces combined.
    grouped,                ///< Flag set to 1 when faces are ordered by region.
    flipped                 ///< Number of faces whose orientation was reversed during mesh preparation.
};

/// @brief Checks the replicated partition permutation and builds its inverse.
inline std::vector<int> inverse_mapping(std::span<const int> part2rank, int size) {
    mpi::require(part2rank.size() == static_cast<std::size_t>(size), "Invalid partition mapping size");
    std::vector<int> rank2part(static_cast<std::size_t>(size), -1);
    for (int part = 0; part < size; ++part) {
        const int rank = part2rank[static_cast<std::size_t>(part)];
        mpi::require(rank >= 0 && rank < size && rank2part[static_cast<std::size_t>(rank)] == -1,
                "Partition mapping must be a permutation of MPI ranks");
        rank2part[static_cast<std::size_t>(rank)] = part;
    }
    return rank2part;
}

/// @brief Builds per-category disk ranges from the saved partition directory.
struct Layout {
    std::array<U64, category_count> start{}, count{}, total{};
    
    /// @brief Accumulates partition-ordered prefixes and selects one partition's counts.
    Layout(std::span<const U64> directory, int part, int size) {
        mpi::require(directory.size() == static_cast<std::size_t>(size) * row_size,
                     "Invalid partition directory size");
        for (int p = 0; p < size; ++p) {
            for (std::size_t c = 0; c < category_count; ++c) {
                const U64 n = directory[static_cast<std::size_t>(p) * row_size + c];
                if (p == part) { start[c] = total[c]; count[c] = n; }
                mpi::require(n <= std::numeric_limits<U64>::max() - total[c], "File layout overflow");
                total[c] += n;
            }
        }
    }
};

/// @brief Visits all persistent SoA arrays in a fixed collective operation order.
template<class Mesh, class Visitor> void visit_arrays(Mesh& m, Visitor&& visit) {
    // The category controls a dataset's partition prefix, not its element datatype.
    visit("cells/type", m.cell_type, cells);
    visit("cells/gid", m.cell_gid, cells);
    visit("cells/donor", m.cell_donor, cells);
    visit("cells/offsets", m.cell_nodes_offsets, cell_offsets);
    visit("cells/nodes", m.cell_nodes, cell_indices);
    visit("cells/centroid_x", m.cell_centroid_x, cells);
    visit("cells/centroid_y", m.cell_centroid_y, cells);
    visit("cells/centroid_z", m.cell_centroid_z, cells);
    visit("cells/volume", m.cell_volume, cells);
    visit("nodes/gid", m.node_gid, nodes);
    visit("nodes/x", m.node_x, nodes);
    visit("nodes/y", m.node_y, nodes);
    visit("nodes/z", m.node_z, nodes);
    visit("faces/owner", m.face_owner, faces);
    visit("faces/neighbour", m.face_neigh, faces);
    visit("faces/type", m.face_type, faces);
    visit("faces/patch", m.face_patch, faces);
    visit("faces/local_index", m.face_local_index, faces);
    visit("faces/offsets", m.face_nodes_offsets, face_offsets);
    visit("faces/nodes", m.face_nodes, face_indices);
    visit("faces/centroid_x", m.face_centroid_x, faces);
    visit("faces/centroid_y", m.face_centroid_y, faces);
    visit("faces/centroid_z", m.face_centroid_z, faces);
    visit("faces/normal_x", m.face_normal_x, faces);
    visit("faces/normal_y", m.face_normal_y, faces);
    visit("faces/normal_z", m.face_normal_z, faces);
    visit("faces/area", m.face_area, faces);
    visit("halo/ranks", m.nb_ranks, peers);
    visit("halo/send_offsets", m.send_offsets, peer_offsets);
    visit("halo/recv_offsets", m.recv_offsets, peer_offsets);
    visit("halo/send_owned", m.send_owned_local, send_indices);
    visit("halo/recv_ghost", m.recv_ghost_local, recv_indices);
    visit("patches/offsets", m.patch_face_offsets, patch_offsets);
    visit("patches/faces", m.patch_faces, patch_indices);
}

/// @brief Converts a file count to a representable local mesh count.
inline LocalIndex local_count(U64 value) {
    mpi::require(value <= static_cast<U64>(std::numeric_limits<LocalIndex>::max()),
            "HDF5 mesh count exceeds LocalIndex");
    return static_cast<LocalIndex>(value);
}

} // namespace krona::io::solver_mesh::detail