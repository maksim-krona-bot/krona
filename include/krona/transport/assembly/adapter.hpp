#pragma once

#include <krona/mpi/error.hpp>
#include <krona/transport/assembly/slices.hpp>

#include <cstddef>

namespace krona::transport::assembly {

/// @brief Opens one equation-variable pair across all blocks of a CSR or BSR matrix.
/// The caller initializes new entries and commits the matrix after assembly.
/// @tparam Matrix KRONA CSR or BSR matrix storing the coefficients.
/// @tparam Assembly Plan exposing the matrix graph and its row and face entry maps.
/// @tparam Exec Execution space on which the matrix view will be accessed.
/// @param matrix Matrix sharing the assembly graph.
/// @param assembly Plan supplying entry maps for the same local mesh.
/// @param exec Execution instance used for all accesses to the returned view.
/// @param equation Row inside each block, zero for CSR.
/// @param variable Column inside each block, zero for CSR.
/// @return Writable coefficient view with its entry map.
template<class Matrix, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_matrix_view(Matrix& matrix, const Assembly& assembly,
                                    const Exec& exec, LocalIndex equation, LocalIndex variable) {
    mpi::require(matrix.pattern().shares_graph(assembly.pattern()),
                 "Transport assembly: matrix must share the face assembly graph");
    const auto width = matrix.block_size();
    mpi::require(equation >= 0 && equation < width && variable >= 0 && variable < width, "Transport assembly: invalid block component");

    if constexpr (Matrix::block_storage) {
        return component(BlockView{matrix.edit_blocks(exec), assembly.entry_map()},
                         static_cast<std::size_t>(equation), static_cast<std::size_t>(variable));
    } else {
        return MatrixView{matrix.edit_values(exec), assembly.entry_map()};
    }
}

/// @brief Opens one diagonal component of each block for scalar assembly.
/// @tparam Matrix CSR or BSR matrix providing native coefficient storage.
/// @tparam Assembly Face assembly plan sharing the matrix graph.
/// @tparam Exec Execution space for native access.
/// @param matrix Matrix to edit.
/// @param assembly Plan supplying the local entry map.
/// @param exec Execution instance for the edit.
/// @param component Equation and variable index, zero for CSR.
/// @return Writable scalar matrix slice.
template<class Matrix, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_matrix_view(Matrix& matrix, const Assembly& assembly,
                                    const Exec& exec = {}, LocalIndex component = 0) {
    return make_matrix_view(matrix, assembly, exec, component, component);
}

/// @brief Opens one matrix slice and the RHS of the selected equation for additive assembly.
/// @tparam Matrix KRONA CSR or BSR matrix storing the coefficients.
/// @tparam Vector Owned RHS with cell components stored together.
/// @tparam Assembly Plan exposing the graph and the corresponding entry map.
/// @tparam Exec Kokkos execution space used for the native views and assembly submissions.
/// @param matrix Matrix that shares its graph with assembly.
/// @param rhs Right-hand side on the matrix's point distribution.
/// @param assembly Entry map with the same local cell and face numbering as the spatial operator.
/// @param exec Execution instance on which the views will be used.
/// @param equation Row inside each block and component in the cell-major RHS, zero for CSR.
/// @param variable Column inside each block, zero for CSR.
/// @return Writable matrix coefficients, component RHS view, and their entry map.
/// @details Native access may synchronize host changes. The caller initializes new targets and commits both wrappers.
template<class Matrix, class Vector, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_system_view(Matrix& matrix, Vector& rhs, const Assembly& assembly,
                                    const Exec& exec, LocalIndex equation, LocalIndex variable) {
    mpi::require(rhs.distribution().shares_map(matrix.distribution()),
                 "Transport assembly: RHS must share the matrix distribution");
    const auto target = make_matrix_view(matrix, assembly, exec, equation, variable);
    const auto width = matrix.block_size();
    const auto native_rhs = rhs.edit(exec);
    const auto rows = rhs_pack<1>(Kokkos::subview(native_rhs, Kokkos::ALL(), 0),
                                  static_cast<std::size_t>(width), static_cast<std::size_t>(equation));
    mpi::require(rows.size() == assembly.pattern().distribution().local_size(),
                 "Transport assembly: RHS length differs from the graph");
    return SystemView{target.values, rows.template component<0>(), target.entries};
}

/// @brief Opens a diagonal matrix component and its matching RHS.
/// @tparam Matrix CSR or BSR matrix providing native coefficient storage.
/// @tparam Vector Cell-major vector on the matrix point distribution.
/// @tparam Assembly Face assembly plan sharing the matrix graph.
/// @tparam Exec Execution space for native access.
/// @param matrix Matrix to edit.
/// @param rhs Vector to edit.
/// @param assembly Plan supplying the local entry map.
/// @param exec Execution instance for both edits.
/// @param component Equation and variable index, zero for CSR.
/// @return Writable scalar system slice.
template<class Matrix, class Vector, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_system_view(Matrix& matrix, Vector& rhs, const Assembly& assembly,
                                    const Exec& exec = {}, LocalIndex component = 0) {
    return make_system_view(matrix, rhs, assembly, exec, component, component);
}

/// @brief Opens writable access to the native blocks without clearing or committing.
/// The assembly plan must use the operator mesh's local cell and face numbering.
/// @tparam Matrix Block matrix exposing its storage and pattern.
/// @tparam Assembly Plan exposing the graph and the corresponding entry map.
/// @tparam Exec Execution space used to access the blocks.
/// @param matrix BSR matrix from the same graph as assembly.
/// @param assembly Plan that maps an owned cell or face side to a matrix entry.
/// @param exec Instance on which the assembly kernels will use the view.
/// @return BlockView borrowing matrix's writable blocks and assembly's entry map.
template<class Matrix, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_block_view(Matrix& matrix, const Assembly& assembly, const Exec& exec = {}) {
    mpi::require(matrix.pattern().shares_graph(assembly.pattern()),
                 "Block assembly: matrix must share the face assembly graph");
    return BlockView{matrix.edit_blocks(exec), assembly.entry_map()};
}

} // namespace krona::transport::assembly
