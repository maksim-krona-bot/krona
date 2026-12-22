#pragma once

#include <krona/execution/utils.hpp>
#include <krona/mesh/host/mesh_part.hpp>

#include <cstddef>
#include <vector>

namespace krona::linalg {

/// @brief Precomputed slots for adding face contributions to sparse coefficients.
/// @tparam Space Kokkos memory space holding the lookup arrays.
/// @details Each slot indexes one scalar in CSR or one whole dense block in BSR.
template<class Space>
struct FaceAssemblyMap {
    using memory_space = Space;
    using view_type = Kokkos::View<const std::size_t*, Space>;
    view_type owner_entries;     ///< A(owner, neighbour) for internal and MPI interface faces.
    view_type neighbour_entries; ///< A(neighbour, owner) for internal faces with two owned cells.
    view_type diagonal;          ///< A(cell, cell) for each owned cell.
};

/// @brief Builds device lookup arrays mapping faces and owned cells to caller-defined coefficient slots.
/// @details Local and blocking: uploads finish before returning.
/// @tparam Exec Kokkos execution space whose memory space holds the returned maps.
/// @tparam FindEntry Host callable `(std::size_t local_row, std::size_t local_col) -> std::size_t`.
/// @param mesh Host partition with grouped internal, interface, and physical boundary faces.
/// @param find_entry Host lookup returning the slot for `(owned_row, owned_or_ghost_col)`.
/// @param exec Execution instance used for the blocking upload.
/// @return `FaceAssemblyMap` storing managed const device views.
template<class Exec, class FindEntry>
[[nodiscard]] FaceAssemblyMap<typename Exec::memory_space> make_face_assembly_map(const mesh::host::MeshPart& mesh, 
                                                                     const FindEntry& find_entry, const Exec& exec) {
    return mpi::guarded([&] {
        execution::require_kokkos();
        mpi::require(mesh.faces_grouped && mesh.n_own >= 0 && mesh.n_cells >= mesh.n_own &&
                     mesh.n_internal_faces >= 0 && mesh.n_internal_faces <= mesh.n_inner_faces &&
                     mesh.n_inner_faces <= mesh.n_faces &&
                     mesh.face_owner.size() == static_cast<std::size_t>(mesh.n_faces) &&
                     mesh.face_neigh.size() == mesh.face_owner.size(),
                     "Linalg: face assembly requires grouped face intervals");

        std::vector<std::size_t> diagonal(static_cast<std::size_t>(mesh.n_own));
        std::vector<std::size_t> owner(static_cast<std::size_t>(mesh.n_inner_faces));
        std::vector<std::size_t> neighbour(static_cast<std::size_t>(mesh.n_internal_faces));
        for (std::size_t cell = 0; cell < diagonal.size(); ++cell)
            diagonal[cell] = find_entry(cell, cell);
        for (std::size_t face = 0; face < mesh.face_owner.size(); ++face) {
            const auto row = mesh.face_owner[face];
            const auto column = mesh.face_neigh[face];
            mpi::require(row >= 0 && row < mesh.n_own && column != row,
                         "Linalg: invalid face endpoints");
            if (face >= owner.size()) {
                mpi::require(column == -1, "Linalg: face endpoints disagree with grouped face intervals");
                continue;
            }
            const bool internal = face < neighbour.size();
            const bool valid_column = internal ? (column >= 0 && column < mesh.n_own) :
                                                (column >= mesh.n_own && column < mesh.n_cells);
            mpi::require(valid_column,
                         "Linalg: face endpoints disagree with grouped face intervals");
            const auto i = static_cast<std::size_t>(row);
            const auto j = static_cast<std::size_t>(column);
            owner[face] = find_entry(i, j);
            if (internal) neighbour[face] = find_entry(j, i);
        }

        using Space = typename Exec::memory_space;
        using Buffer = Kokkos::View<std::size_t*, Space>;
        using Host = Kokkos::View<const std::size_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        const Buffer d(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "linalg/face_diagonal"), diagonal.size());
        const Buffer o(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "linalg/face_owner_entries"), owner.size());
        const Buffer n(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "linalg/face_neighbour_entries"), neighbour.size());
        const auto upload = [&](const Buffer& view, const std::vector<std::size_t>& entries) {
            Kokkos::deep_copy(exec, view, Host(entries.data(), entries.size()));
        };
        // The device copies borrow the three host arrays until the execution instance completes.
        execution::complete(exec, [&] {
            upload(d, diagonal);
            upload(o, owner);
            upload(n, neighbour);
        });
        return FaceAssemblyMap<Space>{o, n, d};
    });
}

} // namespace krona::linalg
