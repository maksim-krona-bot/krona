#pragma once

#include <krona/transport/assembly/detail/accumulate.hpp>
#include <krona/transport/compressible/detail/assembly_output.hpp>
#include <krona/transport/viscous/boundary_jacobian.hpp>
#include <krona/transport/viscous/status.hpp>

namespace krona::transport::viscous::detail {

/// @brief Adds one boundary face's flux or derivative to the owner.
/// Boundary work items can share an owner, so the updates are atomic.
/// @tparam Jacobian True to add a diagonal Jacobian block, false to add a viscous residual contribution.
/// @tparam R Scalar type used for face geometry, primitive states, fluxes and their derivatives.
/// @tparam A Scalar type used to multiply the face contribution by its area before the atomic update.
/// @tparam Target Writable five-component residual pack or a block view with its entry map.
/// @tparam Inputs Reader for the owner's primitive state and Cartesian gradients of u, v, w and T.
/// @tparam Properties Device-callable policy that evaluates viscosity and thermal conductivity.
/// @tparam Model Physical boundary model used to resolve the face state.
/// @tparam Linearization Policy that computes the boundary flux Jacobian with respect to the owner's conservative variables.
/// @tparam Flags Writable device view of error flags shared by the assembly batch.
/// @tparam Areas Read-only view of face areas indexed by local face ID.
template<bool Jacobian, class R, class A, class Target, class Inputs,
         class Properties, class Model, class Linearization, class Flags, class Areas>
struct BoundaryFaces {
    Target target;           ///< Writable 5-component residual pack or BSR block view with entry map.
    Inputs inputs;           ///< Reader for owner primitive state and Cartesian gradients.
    Properties properties;   ///< Molecular viscosity and thermal conductivity policy.
    Model model;             ///< Physical boundary model active on the patch.
    Linearization linearize; ///< Boundary flux derivative policy (used when `Jacobian` is true).
    Flags flags;             ///< Writable batch diagnostics.
    R bulk;                  ///< Uniform bulk viscosity.
    Areas areas;             ///< Face areas indexed by local face ID.

    /// @brief Dispatches one boundary face using either a per-face model or the shared patch model.
    /// @tparam Condition Typed boundary condition assigned to the patch.
    /// @param context Face geometry and evaluation time.
    /// @param condition Boundary condition for this face.
    template<class Condition>
    KOKKOS_INLINE_FUNCTION void operator()(const boundary::FaceContext<R>& context, const Condition& condition) const {
        const std::size_t owner = static_cast<std::size_t>(context.owner);
        const auto state = inputs.template state<R>(owner);
        const auto gradients = inputs.template gradients<R>(owner);
        if constexpr (requires { model.at(context, condition); })
            apply(context, condition, model.at(context, condition), owner, state, gradients);
        else
            apply(context, condition, model, owner, state, gradients);
    }

private:
    /// @brief Prepares the boundary face and atomically adds its residual or Jacobian contribution.
    /// @tparam Condition Typed boundary condition assigned to the patch.
    /// @tparam LocalModel Physical model active on this face.
    /// @param context Face geometry and evaluation time.
    /// @param condition Boundary condition for this face.
    /// @param local Local or shared physical boundary model.
    /// @param owner Local index of the adjacent owned cell.
    /// @param state Owner cell primitive state.
    /// @param gradients Owner cell Cartesian gradients.
    template<class Condition, class LocalModel>
    KOKKOS_INLINE_FUNCTION void apply(const boundary::FaceContext<R>& context, const Condition& condition,
                                      const LocalModel& local, std::size_t owner,
                                      State<R> state, Gradients<R> gradients) const {
        const A area = static_cast<A>(areas(static_cast<std::size_t>(context.face)));

        BoundaryFace<R> face;
        if (!positive(area) ||
            !prepare_boundary(context, condition, local, state, gradients, properties, bulk, face)) {
            flags.set(Error::BoundaryFace);
            return;
        }
        
        if constexpr (Jacobian) {
            const auto result = linearize(BoundaryLinearizationInput<R>{context, state, gradients, face},
                                          condition, local, properties);
            const auto entry = target.entries.diagonal(owner);
            if (!result.valid || entry >= target.blocks.extent(0)) {
                flags.set(Error::Jacobian);
                return;
            }

            // The mass equation has no molecular transport contribution.
            for (std::size_t row = 1; row < 5; ++row)
                for (std::size_t column = 0; column < 5; ++column)
                    if (!assembly::detail::atomic_add(&target.blocks(entry, row, column),
                            area * static_cast<A>(result.block(row, column)))) flags.set(Error::Jacobian);
        } else {
            const auto result = outward_flux(face.data);
            if (!result.valid()) {
                flags.set(Error::BoundaryFace);
                return;
            }
            Kokkos::Array<A, 5> contribution{};
            compressible::detail::accumulate_flux(contribution, result.value, -area);
            for (std::size_t c = 1; c < contribution.size(); ++c)
                if (!assembly::detail::atomic_add(&target(owner, c), contribution[c])) flags.set(Error::Residual);
        }
    }
};

} // namespace krona::transport::viscous::detail
