#pragma once

#include <krona/transport/detail/views.hpp>

namespace krona::transport::assembly {

/// @brief Validates the writable shape and memory of a rectangular block slice.
/// @tparam Exec Execution space writing the blocks.
/// @tparam Rows Number of selected equations.
/// @tparam Columns Number of selected variables.
/// @tparam Blocks Rank-three view indexed by entry, equation and variable.
/// @param blocks Borrowed storage with arbitrary native strides.
template<class Exec, std::size_t Rows, std::size_t Columns, class Blocks>
void validate_blocks(const Blocks& blocks) {
    static_assert(Rows > 0 && Columns > 0 && Blocks::rank == 3);
    static_assert(std::is_floating_point_v<typename Blocks::value_type> &&
                  !std::is_const_v<typename Blocks::value_type>);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename Blocks::memory_space>::accessible);
    mpi::require(blocks.extent(1) == Rows && blocks.extent(2) == Columns &&
                 (!blocks.extent(0) || (blocks.data() && blocks.stride(0) && blocks.stride(1) && blocks.stride(2))),
                 "Transport assembly: incompatible block dimensions or storage");
}

/// @brief Checks the diagonal map used by both cell-local and face-based operators.
/// @tparam Exec Execution space reading the map.
/// @tparam Entries Entry map with one diagonal slot per owned row.
/// @param entries Borrowed map for this matrix.
/// @param rows Local owned-cell count.
template<class Exec, class Entries>
void validate_diagonal(const Entries& entries, std::size_t rows) {
    mpi::require(entries.diagonal.extent(0) == rows, "Transport assembly: incompatible diagonal entry map");
    transport::detail::validate_view<Exec>(entries.diagonal, rows);
}

/// @brief Checks the maps for both sides of internal faces and the owned side of MPI interfaces.
/// @tparam Exec Execution space used for assembly.
/// @tparam Entries Mesh-to-matrix entry map.
/// @tparam Sizes Local mesh sizes.
/// @param entries Map using the same local numbering as the mesh.
/// @param sizes Cell and face counts. Map values must belong to the caller's matrix graph.
template<class Exec, class Entries, class Sizes>
void validate_face_entries(const Entries& entries, const Sizes& sizes) {
    const auto owned = static_cast<std::size_t>(sizes.n_own);
    const auto inner = static_cast<std::size_t>(sizes.n_inner_faces);
    const auto internal = static_cast<std::size_t>(sizes.n_internal_faces);
    mpi::require(entries.diagonal.extent(0) == owned && entries.owner_entries.extent(0) == inner &&
                 entries.neighbour_entries.extent(0) == internal,
                 "Transport assembly: incompatible system slice/entry map");
    validate_diagonal<Exec>(entries, owned);
    transport::detail::validate_view<Exec>(entries.owner_entries, inner);
    transport::detail::validate_view<Exec>(entries.neighbour_entries, internal);
}

/// @brief Checks the matrix and optional RHS for a single equation-variable pair.
/// @tparam Exec Execution space used for assembly.
/// @tparam AddRhs True when the operator also writes the RHS.
/// @tparam Target MatrixView, SystemView or an equivalent descriptor.
/// @tparam Sizes Local mesh sizes.
/// @param target Initialized scalar slice to increment.
/// @param sizes Required local counts for the entry map and RHS.
template<class Exec, bool AddRhs, class Target, class Sizes>
void validate_system(const Target& target, const Sizes& sizes) {
    transport::detail::validate_output<Exec>(target.values, target.values.extent(0));
    if constexpr (AddRhs) {
        const auto rows = static_cast<std::size_t>(sizes.n_own);
        transport::detail::validate_output<Exec>(target.rhs, rows);
        mpi::require(target.rhs.extent(0) == rows, "Transport assembly: incompatible system slice/entry map");
    }
    validate_face_entries<Exec>(target.entries, sizes);
}

/// @brief Checks the input and output of a scalar residual and rejects identical base pointers.
/// @tparam Exec Execution space reading and writing fields.
/// @tparam Field Readable cell field.
/// @tparam Output Writable residual.
/// @param field Input covering the required cells.
/// @param output Initialized destination, disjoint from the input.
/// @param count Required input length, including ghosts when used.
/// @param rows Number of owned rows to update.
template<class Exec, class Field, class Output>
void validate_residual(const Field& field, const Output& output, std::size_t count, std::size_t rows) {
    transport::detail::validate_view<Exec>(field, count);
    transport::detail::validate_output<Exec>(output, rows);
    mpi::require(!rows || static_cast<const void*>(field.data()) != static_cast<const void*>(output.data()),
                 "Transport assembly: in-place residual is unsupported");
}

} // namespace krona::transport::assembly
