#pragma once

#include <krona/mesh/device/mesh_view.hpp>

#include <cstddef>

namespace krona::mesh::device::validation {

/// @brief Checks that each cell's node count matches its declared element type.
/// @tparam Space Kokkos memory space of the mesh view.
/// @tparam Rules Policy providing a device-callable `cell_nodes(type)` returning the expected
/// node count (for example `8` for a hexahedron), or `0` for an unsupported type.
/// @details Validate `CellNodes` shapes and CSR structure before running over all local cells.
template <class Space, class Rules>
struct ValidateCellTypes {
    MeshView<Space> mesh; ///< Base mesh view providing `cell_type` and `cell_nodes_offsets`.
    Rules rules;          ///< Element-topology rule table supplying expected node counts.

    /// @brief Checks that cell `c` has a supported element type and matching node count.
    /// @param c Local cell index in `[0, n_cells)`.
    /// @param bad Reduction counter incremented by `1` when cell `c` fails.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t c, std::size_t& bad) const {
        const auto& a = mesh.connectivity;
        const auto b = a.cell_nodes_offsets(c), e = a.cell_nodes_offsets(c + 1);
        const auto expected = rules.cell_nodes(a.cell_type(c));
        if (expected == 0 || b > e || e > a.cell_nodes.extent(0) || e - b != expected)
            ++bad;
    }
};

/// @brief Checks each face's node count and local facet index within its owner cell.
/// @tparam Space Kokkos memory space of the mesh view.
/// @tparam Rules Policy providing device-callable `face_nodes(type)` and `cell_faces(type)`
/// returning expected counts, or `0` for unsupported types.
/// @details Validate `FaceNodes`, `FaceCells`, and `CellNodes` before running over all local faces.
template <class Space, class Rules>
struct ValidateFaceTypes {
    MeshView<Space> mesh; ///< Base mesh view providing face/cell types, owners, and facet slots.
    Rules rules;          ///< Element-topology rule table supplying expected face and node counts.

    /// @brief Checks that face `f` matches its facet type and fits within its owner cell's facets.
    /// @param f Local face index in `[0, n_faces)`.
    /// @param bad Reduction counter incremented by `1` when face `f` fails.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t f, std::size_t& bad) const {
        const auto& a = mesh.connectivity;
        const auto b = a.face_nodes_offsets(f), e = a.face_nodes_offsets(f + 1);
        const auto expected = rules.face_nodes(a.face_type(f));
        const auto owner = a.face_owner(f);
        if (expected == 0 || b > e || e > a.face_nodes.extent(0) || e - b != expected || owner < 0 ||
            owner >= mesh.sizes.n_own) {
            ++bad;
            return;
        }

        // The local face number must be within the owner's faces.
        if (a.face_local_index(f) >= rules.cell_faces(a.cell_type(static_cast<std::size_t>(owner))))
            ++bad;
    }
};

} // namespace krona::mesh::device::validation
