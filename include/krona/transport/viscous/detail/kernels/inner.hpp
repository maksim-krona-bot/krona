#pragma once

#include <krona/transport/assembly/detail/accumulate.hpp>
#include <krona/transport/compressible/detail/assembly_output.hpp>
#include <krona/transport/viscous/detail/inner_face.hpp>
#include <krona/transport/viscous/detail/linearization.hpp>
#include <krona/transport/viscous/status.hpp>
#include <krona/transport/face_range.hpp>

namespace krona::transport::viscous::detail {

/// @brief Gathers inner-face contributions into one owned cell row per work item.
/// @tparam Jacobian True to assemble compact Jacobian blocks, false to accumulate the viscous residual.
/// @tparam Space Memory space of the mesh views borrowed by the stencil.
/// @tparam R Scalar type used for face states, gradients, fluxes and their derivatives.
/// @tparam A Scalar type used to multiply face contributions by area and accumulate them in each row.
/// @tparam Target Writable five-component residual pack or, for Jacobian assembly, a block view with its entry map.
/// @tparam Inputs Reader for cell primitives (p, u, v, w, T) and Cartesian gradients of u, v, w and T.
/// @tparam Properties Device-callable policy that evaluates viscosity and thermal conductivity at the face state.
/// @tparam EOS Equation of state used to convert Jacobian columns from primitive to conservative variables.
/// @tparam Flags Writable device view of error flags shared by the assembly batch.
template<bool Jacobian, class Space, class R, class A, class Target, class Inputs,
         class Properties, class EOS, class Flags>
struct InnerRows {
    StencilData<Space> stencil; ///< Borrowed mesh geometry and cell-to-face connectivity.
    Target target;              ///< Writable 5-component residual pack or BSR block view with entry map.
    Inputs inputs;              ///< Reader for cell primitive states and Cartesian gradients.
    Properties properties;      ///< Molecular viscosity and thermal conductivity policy.
    EOS eos;                    ///< Equation of state used for inner Jacobian conversion to conservative variables.
    Flags flags;                ///< Writable batch diagnostics.
    FaceRange range;            ///< Half-open local inner-face interval.
    R bulk;                     ///< Uniform bulk viscosity.

    /// @brief Accumulates inner-face viscous residual or Jacobian contributions for one owned cell row.
    /// @param cell_id Local index of the owned cell row.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell_id) const {
        const std::size_t cell = static_cast<std::size_t>(cell_id);
        const auto state = inputs.template state<R>(cell);
        const auto gradients = inputs.template gradients<R>(cell);
        const bool cell_valid = valid(state) && valid(gradients);
        Kokkos::Array<A, 5> residual{};
        math::Matrix5<A> own_primitive_sum;
        math::Matrix5<R> own_jacobian;
        bool own_jacobian_ready = false;
        bool own_jacobian_valid = false;
        bool touched = false;

        for (auto i = stencil.offsets(cell); i < stencil.offsets(cell + 1); ++i) {
            const auto face = stencil.faces(i);
            if (face < range.begin || face >= range.end) continue;
            if (!cell_valid) {
                flags.set(Error::InnerFace);
                break;
            }

            const std::size_t f = static_cast<std::size_t>(face);
            const std::size_t owner = static_cast<std::size_t>(stencil.owner(f));
            const std::size_t neighbour = static_cast<std::size_t>(stencil.neighbour(f));
            const bool on_owner = owner == cell;
            const std::size_t other = on_owner ? neighbour : owner;

            const auto adjacent = inputs.template state<R>(other);
            const auto adjacent_gradients = inputs.template gradients<R>(other);

            const auto left = on_owner ? state : adjacent;
            const auto right = on_owner ? adjacent : state;
            const auto geometry = stencil.template inner_geometry<R>(f, owner, neighbour);

            FaceData<R> data;
            if (!prepare_inner(geometry, left, right, on_owner ? gradients : adjacent_gradients,
                               on_owner ? adjacent_gradients : gradients, properties, bulk, data)) {
                flags.set(Error::InnerFace);
                continue;
            }
            const A outward_area = (on_owner ? A{1} : A{-1}) * static_cast<A>(stencil.area(f));
            
            if constexpr (Jacobian) {
                const auto stress = surface(data);
                if (!stress.valid()) {
                    flags.set(Error::InnerFace);
                    continue;
                }
                if (!own_jacobian_ready) {
                    own_jacobian_valid = primitive_to_conservative_matrix(state, eos, own_jacobian);
                    own_jacobian_ready = true;
                }
                if (!own_jacobian_valid) {
                    flags.set(Error::Jacobian);
                    continue;
                }
                const R own_sign = on_owner ? R{-1} : R{1};
                const R own_weight = on_owner ? geometry.owner_weight : R{1} - geometry.owner_weight;
                const R slope = own_sign / geometry.height;
                math::Matrix5<R> own, off, off_jacobian, off_block;
                inner_primitive_blocks(data, stress.value.traction, slope, own_weight, own, off);
                if (!primitive_to_conservative_matrix(adjacent, eos, off_jacobian) ||
                    !inner_conservative_block(off, off_jacobian, off_block)) {
                    flags.set(Error::Jacobian);
                    continue;
                }

                const auto entry = on_owner ? target.entries.owner_entries(f) : target.entries.neighbour_entries(f);
                if (!assembly::detail::add_block(target.blocks, entry, off_block, outward_area))
                    flags.set(Error::Jacobian);
                // Sum primitive own-side blocks first; dW/dU(cell) is constant across all incident faces.
                assembly::detail::accumulate_block(own_primitive_sum, own, outward_area);
            } else {
                const auto flux = outward_flux(data);
                if (!flux.valid()) {
                    flags.set(Error::InnerFace);
                    continue;
                }
                compressible::detail::accumulate_flux(residual, flux.value, -outward_area);
            }
            touched = true;
        }

        if (!touched) return;
        if constexpr (Jacobian) {
            math::Matrix5<A> diagonal;
            if (!inner_conservative_block(own_primitive_sum, own_jacobian, diagonal) ||
                !assembly::detail::add_block(target.blocks, target.entries.diagonal(cell), diagonal, A{1}))
                flags.set(Error::Jacobian);
        } else {
            if (!assembly::detail::add_row(target, cell, residual)) flags.set(Error::Residual);
        }
    }
};

} // namespace krona::transport::viscous::detail
