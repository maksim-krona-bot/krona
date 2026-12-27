#pragma once

#include <krona/fields/pack.hpp>
#include <krona/transport/assembly/views.hpp>
#include <krona/transport/detail/views.hpp>

#include <utility>

namespace krona::transport::assembly {

/// @brief Selects consecutive equations and variables in every native matrix block.
/// @tparam Rows Number of selected equations.
/// @tparam Columns Number of selected variables.
/// @tparam Blocks Writable rank-three Kokkos view, including a strided subview.
/// @tparam Entries Mesh entry map shared by every block slice.
/// @param target Full block view or a previously selected subblock.
/// @param equation First equation relative to target.
/// @param variable First variable relative to target.
/// @return Borrowed rectangular block view with unchanged entry numbering.
template<std::size_t Rows, std::size_t Columns = Rows, class Blocks, class Entries>
[[nodiscard]] auto subblock(BlockView<Blocks, Entries> target, std::size_t equation, std::size_t variable) {
    static_assert(Rows > 0 && Columns > 0 && Blocks::rank == 3);
    const auto nr = target.blocks.extent(1);
    const auto nc = target.blocks.extent(2);
    mpi::require(Rows <= nr && equation <= nr - Rows && Columns <= nc && variable <= nc - Columns,
                 "Transport assembly: subblock exceeds equation or variable range");
    return BlockView{Kokkos::subview(target.blocks, Kokkos::ALL(), std::pair{equation, equation + Rows},
                                     std::pair{variable, variable + Columns}), target.entries};
}

/// @brief Selects one scalar coefficient across the blocks of an open matrix.
/// @tparam Blocks Native or strided block storage.
/// @tparam Entries Shared mesh entry map.
/// @param target Full matrix or rectangular part of it.
/// @param equation Relative equation index.
/// @param variable Relative variable index.
/// @return Rank-one view and entry map for a scalar operator.
template<class Blocks, class Entries>
[[nodiscard]] auto component(BlockView<Blocks, Entries> target, std::size_t equation, std::size_t variable) {
    mpi::require(equation < target.blocks.extent(1) && variable < target.blocks.extent(2),
                 "Transport assembly: invalid block component");
    return MatrixView{Kokkos::subview(target.blocks, Kokkos::ALL(), equation, variable), target.entries};
}

/// @brief Borrows consecutive equations from a flattened, cell-major RHS or residual.
/// @tparam Count Number of equations to expose in pack order.
/// @tparam View Writable rank-one Kokkos view, possibly a column of a multivector.
/// @param values Initialized entries ordered by cell, then equation.
/// @param width Total number of equations per owned cell.
/// @param first First selected equation.
/// @return A strided component pack borrowing the original allocation, including on empty ranks.
template<std::size_t Count, class View>
[[nodiscard]] auto rhs_pack(View values, std::size_t width, std::size_t first = 0) {
    static_assert(Count > 0 && View::rank == 1);
    static_assert(std::is_floating_point_v<typename View::value_type> && !std::is_const_v<typename View::value_type>);
    mpi::require(width >= Count && first <= width - Count && values.extent(0) % width == 0,
                 "Transport assembly: invalid RHS layout or equation range");
    using Column = Kokkos::View<typename View::value_type*, Kokkos::LayoutStride, typename View::memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const auto cells = values.extent(0) / width;
    const auto stride = values.stride(0);
    mpi::require(!cells || (values.data() && stride > 0), "Transport assembly: invalid RHS storage");
    const auto column = [&](std::size_t c) {
        auto* ptr = values.data();
        if (cells) ptr += (first + c) * stride;
        return Column(ptr, Kokkos::LayoutStride(cells, width * stride));
    };
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return fields::pack(column(I)...);
    }(std::make_index_sequence<Count>{});
}

} // namespace krona::transport::assembly
