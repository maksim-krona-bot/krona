#pragma once

#include <krona/mpi/error.hpp>
#include <krona/transport/scalar/system_view.hpp>

#include <cstddef>

namespace krona::transport::scalar {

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
                 "Scalar transport: matrix must share the face assembly graph");
    const auto width = matrix.block_size();
    mpi::require(equation >= 0 && equation < width && variable >= 0 && variable < width, "Scalar transport: invalid block component");

    const auto values = [&] {
        if constexpr (Matrix::block_storage)
            return Kokkos::subview(matrix.edit_blocks(exec), Kokkos::ALL(), equation, variable);
        else return matrix.edit_values(exec);
    }();
    return MatrixView{values, assembly.entry_map()};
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
                 "Scalar transport: RHS must share the matrix distribution");
    const auto target = make_matrix_view(matrix, assembly, exec, equation, variable);
    const auto width = matrix.block_size();
    const auto native_rhs = rhs.edit(exec);
    const auto count = assembly.pattern().distribution().local_size();
    using Scalar = typename Matrix::scalar_type;
    using Rhs = Kokkos::View<Scalar*, Kokkos::LayoutStride, typename decltype(native_rhs)::memory_space,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    // The RHS stores cell components together. Select one component every width entries.
    auto* pointer = count == 0 ? native_rhs.data() : native_rhs.data()+static_cast<std::size_t>(equation)*native_rhs.stride(0);
    const Rhs component_rhs(pointer,
        Kokkos::LayoutStride(count, static_cast<std::size_t>(width)*native_rhs.stride(0)));
    return SystemView{target.values, component_rhs, target.entries};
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

} // namespace krona::transport::scalar
