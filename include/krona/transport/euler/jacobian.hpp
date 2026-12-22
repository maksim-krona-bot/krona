#pragma once

#include <krona/numerics/riemann/state_jacobians.hpp>

namespace krona::transport::euler {

/// @brief Derivatives of the oriented flux per unit area in conservative variable order.
/// @tparam R Scalar type of the derivative entries.
template<class R>
struct FaceJacobians {
    math::Matrix5<R> left;  ///< Derivative with respect to owner state.
    math::Matrix5<R> right; ///< Derivative with respect to neighbour state.
};

/// @brief Approximates the inner-face Jacobian using the two cell-centre states.
/// Treats the Rusanov signal speed as constant while differentiating.
/// @tparam EOS Provides the thermodynamic derivatives for the physical flux Jacobian.
template<class EOS>
struct FrozenRusanov {
    EOS eos; ///< Equation of state providing thermodynamic derivatives for the physical flux Jacobian.

    /// @brief Evaluates `dW/dU` once so row kernels can reuse it across all incident inner faces.
    /// @tparam R Scalar used for the state and matrix entries.
    /// @param state Admissible cell Riemann state.
    /// @return 5x5 primitive-from-conservative Jacobian matrix.
    template<class R>
    KOKKOS_INLINE_FUNCTION math::Matrix5<R> primitive_jacobian(numerics::riemann::State<R> state) const {
        return flow::primitive_from_conservative_jacobian(
            flow::InternalEnergyState<R>{state.density, state.velocity, state.internal_energy}, eos);
    }

    /// @brief Returns the two Jacobian blocks for a face with owner-to-neighbour normal, reusing one `dW/dU`.
    /// @tparam R Scalar used for the states and derivatives.
    /// @param left State at the owner centre.
    /// @param right State at the neighbour centre.
    /// @param unit_normal Unit normal from owner to neighbour.
    /// @param cached_primitive Precomputed `dW/dU` for either `left` or `right`.
    /// @param cached_is_left True if `cached_primitive` belongs to `left`, false for `right`.
    /// @return Left (owner) and right (neighbour) flux-density Jacobian blocks.
    template<class R>
    KOKKOS_INLINE_FUNCTION FaceJacobians<R> operator()(numerics::riemann::State<R> left,
                                                       numerics::riemann::State<R> right,
                                                       numerics::riemann::Vector<R> unit_normal,
                                                       const math::Matrix5<R>& cached_primitive,
                                                       bool cached_is_left) const {
        const R speed = Kokkos::max(Kokkos::abs(left.velocity.dot(unit_normal)) + left.sound_speed,
                                    Kokkos::abs(right.velocity.dot(unit_normal)) + right.sound_speed);
        auto l = cached_is_left ? numerics::riemann::physical_flux_jacobian(left, unit_normal, cached_primitive)
                                : numerics::riemann::physical_flux_jacobian(left, unit_normal, eos);
        auto r = cached_is_left ? numerics::riemann::physical_flux_jacobian(right, unit_normal, eos)
                                : numerics::riemann::physical_flux_jacobian(right, unit_normal, cached_primitive);
        for (std::size_t row = 0; row < 5; ++row) {
            l(row, row) += speed;
            r(row, row) -= speed;
        }
        for (std::size_t k = 0; k < l.values.size(); ++k) {
            l.values[k] *= R{0.5};
            r.values[k] *= R{0.5};
        }
        return {l, r};
    }

    /// @brief Returns the two Jacobian blocks for a face with owner-to-neighbour normal.
    /// @tparam R Scalar used for the states and derivatives.
    /// @param left State at the owner centre.
    /// @param right State at the neighbour centre.
    /// @param unit_normal Unit normal from owner to neighbour.
    /// @return Left (owner) and right (neighbour) flux-density Jacobian blocks.
    template<class R>
    KOKKOS_INLINE_FUNCTION FaceJacobians<R> operator()(numerics::riemann::State<R> left,
                                                       numerics::riemann::State<R> right, 
                                                       numerics::riemann::Vector<R> unit_normal) const {
        return (*this)(left, right, unit_normal, primitive_jacobian(left), true);
    }
};

} // namespace krona::transport::euler
