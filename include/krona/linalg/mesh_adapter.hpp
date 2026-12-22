#pragma once

#include <krona/linalg/csr_input.hpp>
#include <krona/mesh/host/mesh_part.hpp>
#include <krona/mpi/communicator.hpp>

#include <span>

namespace krona::linalg {

/// @brief Maps local cell indices to contiguous global algebraic IDs (owned cells plus ghosts).
/// @details Owned IDs form one contiguous range per rank in existing owned-cell order.
///          Ghost entries hold the IDs assigned by their owning ranks.
struct CellNumbering {
    std::size_t n_owned = 0;                 ///< Length of the owned prefix in `cell_to_global`.
    GlobalOrdinal owned_begin = 0;           ///< First algebraic ID owned by this rank.
    GlobalOrdinal global_cells = 0;          ///< Total owned cells across all ranks.
    std::vector<GlobalOrdinal> cell_to_global; ///< Algebraic ID for each local cell (owned first, then ghosts).

    /// @brief Returns the owned ID prefix in local row order, borrowing `cell_to_global`.
    /// @return Read-only span covering the first `n_owned` entries.
    [[nodiscard]] std::span<const GlobalOrdinal> owned_gids() const noexcept
    { return {cell_to_global.data(), n_owned}; }

    /// @brief Expands each local cell ID into `components` consecutive scalar DOFs without reordering cells.
    /// @param components Positive number of scalar unknowns per cell.
    /// @return Newly allocated vector of length `cell_to_global.size() * components`.
    [[nodiscard]] std::vector<GlobalOrdinal> expanded_gids(int components) const;
};

/// @brief Assigns contiguous algebraic IDs to owned cells and exchanges them to ghost holders.
/// @details All ranks participate collectively. Uses current ownership and local order, ignoring
///          original mesh global IDs. Waits for the MPI exchange before returning.
/// @param mesh Local host partition providing cell counts and halo send/receive lists.
/// @param comm Communicator whose rank numbering matches `mesh`.
/// @return Numbering covering all owned and ghost cells on this rank.
[[nodiscard]] CellNumbering build_cell_numbering(const mesh::host::MeshPart& mesh, mpi::CommView comm);

/// @brief Builds a host CSR graph with one row per owned cell (diagonal plus sorted unique face neighbours).
/// @details Physical boundary faces add no off-diagonal column. Multiple faces connecting the same
///          cell pair merge into a single graph entry.
/// @param mesh Local host partition providing owner and neighbour indices for each face.
/// @param numbering Algebraic IDs matching `mesh`'s local cell ordering (owned plus ghosts).
/// @return Host CSR offsets and global column IDs ready for `CsrPattern`.
[[nodiscard]] CsrInput make_face_csr(const mesh::host::MeshPart& mesh, const CellNumbering& numbering);

} // namespace krona::linalg