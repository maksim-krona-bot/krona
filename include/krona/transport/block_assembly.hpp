#pragma once

#include <krona/mpi/error.hpp>
#include <krona/transport/block_assembly_view.hpp>

namespace krona::transport {

/// @brief Opens writable access to the native blocks without clearing or committing.
/// The assembly plan must use the operator mesh's local cell and face numbering.
/// @tparam Matrix Block matrix exposing its storage and pattern.
/// @tparam Assembly Plan exposing the graph and the corresponding entry map.
/// @tparam Exec Execution space used to access the blocks.
/// @param matrix BSR matrix from the same graph as assembly.
/// @param assembly Plan that maps an owned cell or face side to a matrix entry.
/// @param exec Instance on which the assembly kernels will use the view.
/// @return BlockAssemblyView borrowing matrix's writable blocks and assembly's entry map.
template<class Matrix, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_block_assembly_view(Matrix& matrix, const Assembly& assembly, const Exec& exec = {}) {
    mpi::require(matrix.pattern().shares_graph(assembly.pattern()),
                 "Block assembly: matrix must share the face assembly graph");
    return BlockAssemblyView{matrix.edit_blocks(exec), assembly.entry_map()};
}

} // namespace krona::transport