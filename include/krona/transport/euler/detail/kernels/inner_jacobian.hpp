#pragma once

#include <krona/transport/assembly/detail/accumulate.hpp>
#include <krona/transport/compressible/detail/assembly_output.hpp>
#include <krona/transport/compressible/detail/primitive.hpp>
#include <krona/transport/detail/component_pack.hpp>
#include <krona/transport/euler/detail/stencil_data.hpp>
#include <krona/transport/euler/jacobian.hpp>
#include <krona/transport/euler/state.hpp>
#include <krona/transport/euler/status.hpp>
#include <krona/transport/face_range.hpp>

namespace krona::transport::euler::detail {

/// @brief Assembles one owned block row per work item using cell-centre states.
/// @tparam Space Memory space of the mesh arrays.
/// @tparam R Scalar used to evaluate states and derivatives.
/// @tparam A Scalar used to integrate and sum derivative blocks.
/// @tparam Target Writable native blocks and the map from faces to entries.
/// @tparam Primitives Pack of pressure, velocity and temperature in real cells.
/// @tparam StateLaw Converts primitives to Riemann states.
/// @tparam Linearization Returns the owner and neighbour derivatives of an oriented flux.
/// @tparam Flags Writable batch diagnostics.
template<class Space, class R, class A, class Target, class Primitives, class StateLaw, class Linearization, class Flags>
struct InnerJacobianRows {
    StencilData<Space> data;     ///< Borrowed mesh connectivity, normals, and face areas.
    Target target;               ///< Writable BSR blocks and face/row entry map.
    Primitives values;           ///< Cell-centre primitive pack (`p, u, v, w, T`).
    StateLaw state_law;          ///< Primitive-to-Riemann-state conversion policy.
    Linearization linearization; ///< Inner-face flux derivative policy.
    Flags flags;                 ///< Writable batch diagnostics.
    FaceRange range;             ///< Half-open local inner-face interval.

    /// @brief Assembles all inner-face Jacobian blocks incident to one owned cell row.
    /// @param cell Local index of the owned cell row.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const auto current = prepare_state(state_law, compressible::detail::read_primitive<R>(values, cell));
        if (!state_valid(current)) {
            flags.set(BadState);
            return;
        }

        constexpr bool caches_primitive = requires(const Linearization& lin,
                                                   const numerics::riemann::State<R>& s,
                                                   const numerics::riemann::Vector<R>& n) {
            lin(s, s, n, lin.primitive_jacobian(s), true);
        };
        math::Matrix5<R> current_primitive;
        if constexpr (caches_primitive) current_primitive = linearization.primitive_jacobian(current);

        math::Matrix5<A> diagonal;
        bool touched = false;
        for (auto k = data.offsets(cell); k < data.offsets(cell + 1); ++k) {
            const auto face = data.faces(k);
            if (face < range.begin || face >= range.end) continue;

            const std::size_t f = static_cast<std::size_t>(face);
            const bool owner = data.owner(f) == static_cast<LocalIndex>(cell);
            const std::size_t other = static_cast<std::size_t>(owner ? data.neighbour(f) : data.owner(f));

            const auto adjacent = prepare_state(state_law, compressible::detail::read_primitive<R>(values, other));
            if (!state_valid(adjacent)) {
                flags.set(BadState);
                continue;
            }

            const numerics::riemann::Vector<R> normal{static_cast<R>(data.nx(f)), static_cast<R>(data.ny(f)),
                                                      static_cast<R>(data.nz(f))};

            const auto derivative = [&] {
                if constexpr (caches_primitive)
                    return linearization(owner ? current : adjacent, owner ? adjacent : current, normal,
                                         current_primitive, owner);
                else
                    return linearization(owner ? current : adjacent, owner ? adjacent : current, normal);
            }();
            const A area = static_cast<A>(data.area(f));

            // J is the derivative of outward flux, which is the negative of the assembled residual.
            const A outward = owner ? area : -area;
            const auto entry = owner ? target.entries.owner_entries(f) : target.entries.neighbour_entries(f);

            // Entries in this native block row are written by this thread only.
            const auto& off_diagonal = owner ? derivative.right : derivative.left;
            if (!assembly::detail::add_block(target.blocks, entry, off_diagonal, outward))
                flags.set(BadJacobian);
            assembly::detail::accumulate_block(diagonal, owner ? derivative.left : derivative.right, outward);
            touched = true;
        }
        if (touched && !assembly::detail::add_block(target.blocks, target.entries.diagonal(cell), diagonal, A{1}))
            flags.set(BadJacobian);
    }
};

} // namespace krona::transport::euler::detail
