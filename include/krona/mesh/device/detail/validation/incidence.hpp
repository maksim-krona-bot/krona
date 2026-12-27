#pragma once

#include <krona/mesh/device/detail/validation/common.hpp>
#include <krona/mesh/device/aux_view.hpp>

namespace krona::mesh::device::validation {

namespace detail {

/// @brief Searches a validated CSR row for a specific local ID.
/// @tparam Offsets Rank-one Kokkos view storing row starts and the final offset.
/// @tparam Values Rank-one Kokkos view storing flattened local IDs.
/// @tparam Id Type of the target ID, typically `LocalIndex`.
/// @param offsets CSR row-offset view.
/// @param values CSR flattened-value view.
/// @param row Row index to search.
/// @param id Local ID to look for inside row `row`.
/// @return True when `id` appears at least once in row `row`.
template <class Offsets, class Values, class Id>
KOKKOS_INLINE_FUNCTION bool contains(Offsets offsets, Values values, std::size_t row, Id id) {
    for (std::size_t j = offsets(row); j < offsets(row + 1); ++j)
        if (values(j) == id)
            return true;
    return false;
}

} // namespace detail

/// @brief Checks that selected tables agree on the faces, nodes, and neighbours of each owned cell.
/// @tparam Data Base mesh groups supplying `CellNodes` or `FaceCells`.
/// @tparam Connectivity Auxiliary adjacency groups cross-checked against the base arrays.
/// @tparam Space Kokkos memory space of the mesh and connectivity views.
/// @details Run over `[0, n_own)` after validating the selected CSR tables and index bounds.
template <MeshData Data, AuxConnType Connectivity, class Space>
struct ValidateCellIncidence {
    MeshView<Space> mesh;            ///< Base mesh view supplying cell-node and face-cell connectivity.
    AuxConnectivityView<Space> conn; ///< Auxiliary connectivity view supplying cell/node CSR tables.

    /// @brief Checks cross-table incidence consistency for owned cell `cell`.
    /// @param cell Owned cell index in `[0, n_own)`.
    /// @param bad Reduction counter incremented by `1` if any incidence check fails.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell, std::size_t& bad) const {
        const auto& a = mesh.connectivity;
        bool valid = true;

        // Nodes of an owned cell belong to the prefix used by owned cells.
        if constexpr (has(Data, MeshData::CellNodes))
            for (std::size_t j = a.cell_nodes_offsets(cell); j < a.cell_nodes_offsets(cell + 1); ++j)
                valid &= a.cell_nodes(j) < mesh.sizes.n_nodes_own;

        // Every listed face must touch this cell. If present, the neighbour row must agree.
        if constexpr (has(Data, MeshData::FaceCells) && has(Connectivity, AuxConnType::CellFaces)) {
            for (std::size_t j = conn.cell_faces_offsets(cell); j < conn.cell_faces_offsets(cell + 1); ++j) {
                const auto face = static_cast<std::size_t>(conn.cell_faces(j));
                const auto owner = a.face_owner(face), neighbour = a.face_neigh(face);
                const auto id = static_cast<LocalIndex>(cell);
                valid &= owner == id || neighbour == id;
                if constexpr (has(Connectivity, AuxConnType::CellCellsByFace)) {
                    const auto other = owner == id ? neighbour : owner;
                    if (other >= 0)
                        valid &=
                            detail::contains(conn.cell_cells_face_offsets, conn.cell_cells_face, cell, other);
                }
            }

            if constexpr (has(Connectivity, AuxConnType::CellCellsByFace)) {
                // A cell pair can share several faces. Compare the number of faces with the number of entries.
                for (std::size_t j = conn.cell_cells_face_offsets(cell);
                     j < conn.cell_cells_face_offsets(cell + 1); ++j) {
                    const auto other = conn.cell_cells_face(j);
                    std::size_t expected = 0, actual = 0;
                    for (std::size_t k = conn.cell_faces_offsets(cell); k < conn.cell_faces_offsets(cell + 1);
                         ++k) {
                        const auto f = static_cast<std::size_t>(conn.cell_faces(k));
                        const auto id = static_cast<LocalIndex>(cell);
                        if ((a.face_owner(f) == id && a.face_neigh(f) == other) ||
                            (a.face_neigh(f) == id && a.face_owner(f) == other))
                            ++expected;
                    }
                    for (std::size_t k = conn.cell_cells_face_offsets(cell);
                         k < conn.cell_cells_face_offsets(cell + 1); ++k)
                        if (conn.cell_cells_face(k) == other)
                            ++actual;
                    valid &= expected == actual;
                }
            }
        }

        // Check the reverse link from each of the cell's nodes back to the cell.
        if constexpr (has(Data, MeshData::CellNodes) && has(Connectivity, AuxConnType::NodeCells)) {
            for (std::size_t j = a.cell_nodes_offsets(cell); j < a.cell_nodes_offsets(cell + 1); ++j) {
                const auto node = a.cell_nodes(j);
                if (node < mesh.sizes.n_nodes_own)
                    valid &= detail::contains(conn.node_cells_offsets, conn.node_cells,
                                              static_cast<std::size_t>(node), static_cast<LocalIndex>(cell));
            }
        }

        if constexpr (has(Data, MeshData::CellNodes) && has(Connectivity, AuxConnType::CellCellsByNode)) {
            // Each listed neighbour must share at least one node with this cell.
            for (std::size_t j = conn.cell_cells_node_offsets(cell);
                 j < conn.cell_cells_node_offsets(cell + 1); ++j) {
                const auto other = static_cast<std::size_t>(conn.cell_cells_node(j));
                bool shared = false;
                for (std::size_t k = a.cell_nodes_offsets(cell); k < a.cell_nodes_offsets(cell + 1); ++k)
                    shared |= detail::contains(a.cell_nodes_offsets, a.cell_nodes, other, a.cell_nodes(k));
                valid &= shared;
            }

            // When the reverse table is available, check that no neighbour is missing.
            if constexpr (has(Connectivity, AuxConnType::NodeCells))
                for (std::size_t j = a.cell_nodes_offsets(cell); j < a.cell_nodes_offsets(cell + 1); ++j) {
                    const auto node = static_cast<std::size_t>(a.cell_nodes(j));
                    if (node >= static_cast<std::size_t>(mesh.sizes.n_nodes_own))
                        continue;
                    for (std::size_t k = conn.node_cells_offsets(node); k < conn.node_cells_offsets(node + 1);
                         ++k)
                        if (conn.node_cells(k) != static_cast<LocalIndex>(cell))
                            valid &= detail::contains(conn.cell_cells_node_offsets, conn.cell_cells_node,
                                                      cell, conn.node_cells(k));
                }
        }

        if (!valid)
            ++bad;
    }
};

/// @brief Checks that selected tables agree on the cells and nodes belonging to each face.
/// @tparam Data Base mesh groups supplying `FaceCells`, `FaceNodes`, or `CellNodes`.
/// @tparam Connectivity Auxiliary `CellFaces` and `NodeFaces` groups to cross-check.
/// @tparam Space Kokkos memory space of the mesh and connectivity views.
/// @details Run over `[0, n_faces)` after validating the selected CSR tables and index bounds.
template <MeshData Data, AuxConnType Connectivity, class Space>
struct ValidateFaceIncidence {
    MeshView<Space> mesh;            ///< Base mesh view supplying face-cell, face-node, and cell-node tables.
    AuxConnectivityView<Space> conn; ///< Auxiliary connectivity view supplying cell-to-face and node-to-face tables.

    /// @brief Checks cross-table incidence consistency for local face `face`.
    /// @param face Local face index in `[0, n_faces)`.
    /// @param bad Reduction counter incremented by `1` if any incidence check fails.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t face, std::size_t& bad) const {
        const auto& a = mesh.connectivity;
        bool valid = true;

        // The owner and any owned neighbour must list the face in their rows.
        if constexpr (has(Data, MeshData::FaceCells) && has(Connectivity, AuxConnType::CellFaces)) {
            valid &=
                detail::contains(conn.cell_faces_offsets, conn.cell_faces,
                                 static_cast<std::size_t>(a.face_owner(face)), static_cast<LocalIndex>(face));
            const auto n = a.face_neigh(face);
            if (n >= 0 && n < mesh.sizes.n_own)
                valid &= detail::contains(conn.cell_faces_offsets, conn.cell_faces,
                                          static_cast<std::size_t>(n), static_cast<LocalIndex>(face));
        }

        // Each face node must occur in both connected cells when there is a neighbour.
        if constexpr ((has(Data, MeshData::FaceCells) && has(Data, MeshData::FaceNodes) &&
                       has(Data, MeshData::CellNodes))) {
            const auto o = static_cast<std::size_t>(a.face_owner(face));
            const auto n = a.face_neigh(face);
            for (std::size_t j = a.face_nodes_offsets(face); j < a.face_nodes_offsets(face + 1); ++j) {
                const auto node = a.face_nodes(j);
                valid &= detail::contains(a.cell_nodes_offsets, a.cell_nodes, o, node);
                if (n >= 0)
                    valid &= detail::contains(a.cell_nodes_offsets, a.cell_nodes, static_cast<std::size_t>(n),
                                              node);
            }
        }

        // Check the reverse link from each face node with a NodeFaces row.
        if constexpr (has(Data, MeshData::FaceNodes) && has(Connectivity, AuxConnType::NodeFaces)) {
            for (std::size_t j = a.face_nodes_offsets(face); j < a.face_nodes_offsets(face + 1); ++j) {
                const auto node = a.face_nodes(j);
                if (node < mesh.sizes.n_nodes_own)
                    valid &= detail::contains(conn.node_faces_offsets, conn.node_faces,
                                              static_cast<std::size_t>(node), static_cast<LocalIndex>(face));
            }
        }

        if (!valid)
            ++bad;
    }
};

/// @brief Checks that the cells and faces listed for each owned-used node actually reference it.
/// @tparam Data Base mesh groups supplying `CellNodes` or `FaceNodes`.
/// @tparam Connectivity Auxiliary `NodeCells` and `NodeFaces` groups to check.
/// @tparam Space Kokkos memory space of the mesh and connectivity views.
/// @details Run over `[0, n_nodes_own)` after validating the selected CSR tables and index bounds.
template <MeshData Data, AuxConnType Connectivity, class Space>
struct ValidateNodeIncidence {
    MeshView<Space> mesh;            ///< Base mesh view supplying cell-node and face-node tables.
    AuxConnectivityView<Space> conn; ///< Auxiliary connectivity view supplying node-to-cell and node-to-face tables.

    /// @brief Checks cross-table incidence consistency for owned-used node `node`.
    /// @param node Owned-used node index in `[0, n_nodes_own)`.
    /// @param bad Reduction counter incremented by `1` if any incidence check fails.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t node, std::size_t& bad) const {
        const auto& a = mesh.connectivity;
        bool valid = true;

        // The row belongs to the owned-used prefix, so at least one listed cell must be owned.
        if constexpr (has(Connectivity, AuxConnType::NodeCells)) {
            bool owned_user = false;
            for (std::size_t j = conn.node_cells_offsets(node); j < conn.node_cells_offsets(node + 1); ++j)
                owned_user |= conn.node_cells(j) < mesh.sizes.n_own;
            valid &= owned_user;
        }

        // Follow each listed cell or face back to its node row.
        if constexpr (has(Data, MeshData::CellNodes) && has(Connectivity, AuxConnType::NodeCells))
            for (std::size_t j = conn.node_cells_offsets(node); j < conn.node_cells_offsets(node + 1); ++j)
                valid &= detail::contains(a.cell_nodes_offsets, a.cell_nodes,
                                          static_cast<std::size_t>(conn.node_cells(j)),
                                          static_cast<LocalIndex>(node));
        if constexpr (has(Data, MeshData::FaceNodes) && has(Connectivity, AuxConnType::NodeFaces))
            for (std::size_t j = conn.node_faces_offsets(node); j < conn.node_faces_offsets(node + 1); ++j)
                valid &= detail::contains(a.face_nodes_offsets, a.face_nodes,
                                          static_cast<std::size_t>(conn.node_faces(j)),
                                          static_cast<LocalIndex>(node));

        if (!valid)
            ++bad;
    }
};

} // namespace krona::mesh::device::validation
