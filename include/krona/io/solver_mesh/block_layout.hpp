#pragma once

#include <array>
#include <cstdint>

namespace krona::io::solver_mesh {

/// @brief Identifies a mesh snapshot, including its partitioning and local order.
using DecompositionId = std::array<std::uint8_t, 16>;

/// @brief Row range for one block in a dataset concatenated in block order.
struct BlockSlice {
    std::uint64_t start = 0; ///< First row for this block.
    std::uint64_t count = 0; ///< Number of rows on this block.
    std::uint64_t total = 0; ///< Number of rows across all blocks.
};

/// @brief Local file placement returned alongside an imported mesh.
struct BlockLayout {
    DecompositionId decomposition_id{}; ///< Identity stored in the mesh file.
    int block = -1;                     ///< Block ID in the mesh file.
    int blocks = 0;                     ///< Number of blocks in the mesh file.
    int rank = -1;                      ///< Rank holding this block in the mesh communicator.
    BlockSlice owned_cells;             ///< Owned cell prefix in local mesh order.
    BlockSlice cells;                   ///< Owned and ghost cells in local mesh order.
    BlockSlice boundary_faces;          ///< Boundary face suffix in local mesh order.
};

} // namespace krona::io::solver_mesh
