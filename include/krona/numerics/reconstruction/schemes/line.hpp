#pragma once

#include <krona/numerics/reconstruction/geometry.hpp>
#include <krona/numerics/reconstruction/limiters.hpp>

namespace krona::numerics::reconstruction {

/// @brief Estimates the upstream slope ratio from the local derivative and the jump across the face.
struct DarwishMoukalled {
    /// @brief Computes the virtual-upstream slope ratio for a nonzero jump.
    /// @tparam R Floating-point arithmetic type.
    /// @param gradient_along_span Directional derivative dot(grad, span).
    /// @param jump Sample difference across the line (other - base); caller handles zero.
    /// @return Estimated slope ratio r.
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R gradient_along_span, R jump) const {
        return R{2} * (gradient_along_span / jump) - R{1};
    } // Caller handles an exactly zero jump.
};

/// @brief Uses the interpolation along the centre-to-centre line as is.
struct NoSkewCorrection {
    /// @brief Returns zero skew correction.
    /// @tparam R Floating-point arithmetic type.
    /// @tparam G Gradient vector type.
    /// @tparam V Displacement vector type.
    /// @return Zero of type R.
    template <class R, class G, class V>
    KOKKOS_INLINE_FUNCTION R operator()(G, V, V, R) const {
        return R{0};
    }
};

/// @brief Moves the line interpolation to the actual face point using the local gradient.
struct LinearSkewCorrection {
    /// @brief Computes the transverse gradient projection from the line point to the face point.
    /// @tparam R Floating-point arithmetic type.
    /// @tparam G Gradient vector type.
    /// @tparam V Displacement vector type.
    /// @param gradient Cell gradient vector.
    /// @param offset Displacement from the base cell centroid to the evaluation point.
    /// @param span Displacement from the base cell centroid to the opposite sample.
    /// @param fraction Interpolation fraction along span.
    /// @return Scalar skew correction dot(grad, offset - fraction * span).
    template <class R, class G, class V>
    KOKKOS_INLINE_FUNCTION R operator()(G gradient, V offset, V span, R fraction) const {
        return dot_as<R>(gradient, offset) - fraction * dot_as<R>(gradient, span);
    }
};

namespace detail {

/// @brief Returns side.fraction or projects side.offset onto side.span when negative.
/// @tparam R Floating-point arithmetic type.
/// @tparam S Line-side descriptor exposing fraction, offset and span.
/// @param side Line-side descriptor to query.
/// @return Interpolation fraction asserted to lie in [0, 1].
template <class R, class S>
KOKKOS_INLINE_FUNCTION R face_fraction(const S& side) {
    R fraction = static_cast<R>(side.fraction);
    if (fraction < R{0}) {
        const R length2 = dot_as<R>(side.span, side.span);
        KOKKOS_ASSERT(length2 > R{0});
        fraction = dot_as<R>(side.offset, side.span) / length2;
    }
    KOKKOS_ASSERT(fraction >= R{0} && fraction <= R{1});
    return fraction;
}

} // namespace detail

/// @brief Unlimited kappa-MUSCL profile using the same virtual-upstream construction as DarwishMoukalled.
/// @tparam Gradients Provider of a Cartesian derivative vector at (cell, component).
/// @tparam Parameter Scalar type storing kappa.
/// @tparam Skew Policy adding the transverse correction.
/// @details Kappa=1/3 is the cell-average uniform-grid profile; kappa=1/2 recovers point-valued QUICK there.
template <class Gradients, class Parameter = ComputeReal, class Skew = LinearSkewCorrection>
struct MusclKappa {
    Gradients gradients;                           ///< Provider returning cell gradients at (cell, component).
    Parameter kappa = Parameter{1} / Parameter{3}; ///< Blending parameter (1/3 cell-average, 1/2 QUICK).
    Skew skew{};                                   ///< Transverse skew-correction policy.

    /// @brief Reports the borrowed gradient input and required extent to a host visitor.
    /// @tparam Visitor Host callable accepting (name, provider, extent, InputComponents).
    /// @param visit Callback receiving the gradient input.
    /// @param extent Required base-cell and sample extents.
    template <class Visitor>
    void visit_inputs(Visitor&& visit, StencilExtents extent) const {
        visit("gradient", gradients, extent.base_cells, InputComponents::PerVariable);
    }

    /// @brief Evaluates the unlimited kappa-MUSCL increment for one component.
    /// @tparam R Floating-point arithmetic type.
    /// @tparam S Line-side descriptor exposing cell, other, span, offset and fraction.
    /// @tparam Values Cell-value provider.
    /// @param side Line-side descriptor for the face point.
    /// @param values Cell-value provider.
    /// @param c Zero-based variable index.
    /// @return Reconstruction increment relative to values(side.cell, c).
    template <class R, class S, class Values>
    KOKKOS_INLINE_FUNCTION R increment(const S& side, const Values& values, std::size_t c) const {
        const auto gradient = gradients(side.cell, c);
        const R jump = static_cast<R>(values(side.other, c)) - static_cast<R>(values(side.cell, c));
        const R fraction = detail::face_fraction<R>(side), k = static_cast<R>(kappa);
        // Blend the projected derivative and the jump, then move to the face centroid.
        return fraction * ((R{1} - k) * dot_as<R>(gradient, side.span) + k * jump) +
               skew.template operator()<R>(gradient, side.offset, side.span, fraction);
    }
};

/// @brief Line-based flux limiter with explicit face fraction and optional transverse correction.
/// @tparam Gradients Provider of a Cartesian derivative vector at (cell, component).
/// @tparam Limiter Function of the slope ratio that scales the line increment.
/// @tparam Ratio Function estimating the slope ratio from the local derivative and jump.
/// @tparam Skew Policy adding the transverse correction.
/// @details Recovers the conventional TVD face interpolation on a uniform 1-D midpoint stencil.
template <class Gradients, class Limiter = tvd::VanLeer, class Ratio = DarwishMoukalled,
          class Skew = LinearSkewCorrection>
struct Tvd {
    Gradients gradients; ///< Provider returning cell gradients at (cell, component).
    Limiter limiter{};   ///< Slope-ratio limiter function psi(r).
    Ratio ratio{};       ///< Policy computing slope ratio r from gradient and jump.
    Skew skew{};         ///< Transverse skew-correction policy.

    /// @brief Reports the borrowed gradient input and required extent to a host visitor.
    /// @tparam Visitor Host callable accepting (name, provider, extent, InputComponents).
    /// @param visit Callback receiving the gradient input.
    /// @param extent Required base-cell and sample extents.
    template <class Visitor>
    void visit_inputs(Visitor&& visit, StencilExtents extent) const {
        visit("gradient", gradients, extent.base_cells, InputComponents::PerVariable);
    }

    /// @brief Evaluates the TVD-limited increment for one component.
    /// @tparam R Floating-point arithmetic type.
    /// @tparam S Line-side descriptor exposing cell, other, span, offset and fraction.
    /// @tparam D Cell-value provider.
    /// @param side Line-side descriptor for the face point.
    /// @param values Cell-value provider.
    /// @param c Zero-based variable index.
    /// @return Limited reconstruction increment relative to values(side.cell, c).
    template <class R, class S, class D>
    KOKKOS_INLINE_FUNCTION R increment(const S& side, const D& values, std::size_t c) const {
        const R base = static_cast<R>(values(side.cell, c));
        const R jump = static_cast<R>(values(side.other, c)) - base;
        const auto gradient = gradients(side.cell, c);
        const R fraction = detail::face_fraction<R>(side);
        const R correction = skew.template operator()<R>(gradient, side.offset, side.span, fraction);
        // An exactly zero jump eliminates the line term. The skew term can remain nonzero.
        if (jump == R{0})
            return correction;
        const R r = ratio(dot_as<R>(gradient, side.span), jump);

        const R psi = limiter(r);
        return fraction * psi * jump + Kokkos::min(R{1}, psi) * correction;
    }
};

} // namespace krona::numerics::reconstruction
