#pragma once

#include <krona/mpi/error.hpp>
#include <krona/transport/scalar/system_view.hpp>

#include <cstddef>

namespace krona::transport::scalar {

/// @brief Opens writable CSR entries or one diagonal component of all BSR blocks.
/// The caller initializes new entries and commits the matrix after assembly.
/// @tparam Matrix KRONA CSR or BSR matrix storing the coefficients.
/// @tparam Assembly Plan exposing the matrix graph and its row and face entry maps.
/// @tparam Exec Execution space on which the matrix view will be accessed.
/// @param matrix Matrix sharing the assembly graph.
/// @param assembly Plan supplying entry maps for the same local mesh.
/// @param exec Execution instance used for all accesses to the returned view.
/// @param component Variable selected inside each BSR block, or zero for CSR.
/// @return Writable coefficient view with its entry map.
template<class Matrix, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_matrix_view(Matrix& matrix, const Assembly& assembly,
                                    const Exec& exec = {}, int component = 0) {
    mpi::require(matrix.pattern().shares_graph(assembly.pattern()),
                 "Scalar transport: matrix must share the face assembly graph");
    const auto width = matrix.block_size();
    mpi::require(component >= 0 && component < width, "Scalar transport: invalid block component");

    // For BSR, take the same diagonal component from each block, including off-diagonal blocks.
    const auto values = [&] {
        if constexpr (Matrix::block_storage)
            return Kokkos::subview(matrix.edit_blocks(exec), Kokkos::ALL(), component, component);
        else return matrix.edit_values(exec);
    }();
    return MatrixView{values, assembly.entry_map()};
}

/// @brief Opens native read-write views for additive scalar assembly.
/// @tparam Matrix KRONA CSR or BSR matrix storing the coefficients.
/// @tparam Vector Owned RHS with cell components stored together.
/// @tparam Assembly Plan exposing the graph and the corresponding entry map.
/// @tparam Exec Kokkos execution space used for the native views and assembly submissions.
/// @param matrix Matrix that shares its graph with assembly.
/// @param rhs Right-hand side on the matrix's point distribution.
/// @param assembly Entry map with the same local cell and face numbering as the spatial operator.
/// @param exec Execution instance on which the views will be used.
/// @param component Equation and variable selected within each BSR block, or zero for CSR.
/// @return Writable matrix coefficients, component RHS view, and their entry map.
/// @details Native access may synchronize host changes. The caller initializes new targets and commits both wrappers.
template<class Matrix, class Vector, class Assembly, class Exec = typename Matrix::execution_space>
[[nodiscard]] auto make_system_view(Matrix& matrix, Vector& rhs, const Assembly& assembly,
                                    const Exec& exec = {}, int component = 0) {
    mpi::require(rhs.distribution().shares_map(matrix.distribution()),
                 "Scalar transport: RHS must share the matrix distribution");
    const auto target = make_matrix_view(matrix, assembly, exec, component);
    const auto width = matrix.block_size();
    const auto native_rhs = rhs.edit(exec);
    const auto count = assembly.pattern().distribution().local_size();
    using Scalar = typename Matrix::scalar_type;
    using Rhs = Kokkos::View<Scalar*, Kokkos::LayoutStride, typename decltype(native_rhs)::memory_space,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    // The RHS stores cell components together. Select one component every width entries.
    auto* pointer = count == 0 ? native_rhs.data() : native_rhs.data()+static_cast<std::size_t>(component)*native_rhs.stride(0);
    const Rhs component_rhs(pointer,
        Kokkos::LayoutStride(count, static_cast<std::size_t>(width)*native_rhs.stride(0)));
    return SystemView{target.values, component_rhs, target.entries};
}

} // namespace krona::transport::scalar