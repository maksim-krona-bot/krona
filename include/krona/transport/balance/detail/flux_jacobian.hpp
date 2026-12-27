#pragma once

#include <krona/transport/assembly/detail/accumulate.hpp>
#include <krona/transport/balance/detail/cell_faces.hpp>
#include <krona/transport/balance/diagnostic_group.hpp>

namespace krona::transport::balance::detail {

/// @brief Gathers derivatives of the net outward flux into one owned matrix row.
/// @tparam Space Device memory space of the mesh.
/// @tparam Target Borrowed rectangular block view with face entry maps.
/// @tparam Derivative Pure device provider of owner-oriented face derivatives.
/// @tparam Flags Writable balance diagnostics.
template<class Space, class Target, class Derivative, class Flags>
struct AddFluxJacobian {
    mesh::device::MeshView<Space> mesh;            ///< Grouped face connectivity.
    mesh::device::AuxConnectivityView<Space> conn; ///< Incident faces for each owned cell.
    Target target;                                 ///< Matrix region reserved for this term.
    Derivative derivative;                         ///< Derivatives of the integrated face flux.
    Flags flags;                                   ///< Errors in this batch.

    /// @brief Adds one diagonal block and the off-diagonal contributions of all adjacent cells.
    /// @param cell Local owned-cell index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        using Face = std::remove_cvref_t<decltype(derivative(std::size_t{}))>;
        using Block = typename Face::block_type;
        using Sum = std::common_type_t<AccumulationReal, typename Block::value_type,
                                       typename decltype(target.blocks)::non_const_value_type>;
        math::StaticMatrix<Sum, Block::rows, Block::cols> diagonal;
        const bool valid = visit_cell_faces(mesh, conn, cell, [&](std::size_t face, bool owner, bool inner) {
            const auto value = derivative(face);
            const Sum sign = owner ? Sum{1} : Sum{-1};
            assembly::detail::accumulate_block(diagonal, owner ? value.owner : value.neighbour, sign);
            if (!inner) return true;
            const auto entry = owner ? target.entries.owner_entries(face) : target.entries.neighbour_entries(face);
            return assembly::detail::add_block(target.blocks, entry, owner ? value.neighbour : value.owner, sign);
        });
        const auto i = static_cast<std::size_t>(cell);
        if (!valid || !assembly::detail::add_block(target.blocks, target.entries.diagonal(i), diagonal, Sum{1}))
            flags.set(BadSystem);
    }
};

} // namespace krona::transport::balance::detail
