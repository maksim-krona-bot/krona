#pragma once

#include <krona/transport/scalar/diffusion/face_flux.hpp>

namespace krona::transport::incompressible {

/// @brief Owner-outward Rhie-Chow flux with density, mobility and pressure gradients held fixed.
/// @tparam Real Floating-point type for face arithmetic.
/// @details The pressure jump stays intact to avoid subtracting two large scaled pressures.
/// Relaxation and transient history are separate explicit terms in the predictor.
template<class Real>
struct RhieChowFace {
    Real density;                                    ///< Face density.
    Real area;                                       ///< Face area.
    Real owner_weight;                               ///< Weight of the owner in the face velocity.
    math::Vector3<Real> normal;                      ///< Unit normal from owner to neighbour.
    scalar::diffusion::InteriorFlux<Real> pressure;  ///< Two-point and nonorthogonal volume flux.
    Real gradient_flux;                              ///< Interpolated cell-gradient cancellation.

    /// @brief Evaluates the current contribution before adding any lag terms.
    /// @param velocity Face velocity interpolated with owner_weight.
    /// @param p_owner Owner cell pressure.
    /// @param p_neighbour Neighbour cell pressure.
    /// @return Integrated signed mass flow rate.
    KOKKOS_INLINE_FUNCTION Real mass_flux(math::Vector3<Real> velocity, Real p_owner, Real p_neighbour) const {
        const Real pressure_term =
            pressure.conductance * (p_owner - p_neighbour) + pressure.constant + gradient_flux;
        return density * (area * velocity.dot(normal) + pressure_term);
    }

    /// @brief Gives the slope of mass flow with respect to the pressure jump.
    /// @return Owner pressure coefficient. The neighbour coefficient has the opposite sign.
    KOKKOS_INLINE_FUNCTION Real pressure_coefficient() const { return density * pressure.conductance; }

    /// @brief Gives the velocity coefficients of the owner cell.
    /// @return Derivatives of the mass flow with respect to the three owner velocity components.
    KOKKOS_INLINE_FUNCTION math::Vector3<Real> owner_velocity_coefficient() const {
        return normal * (density * area * owner_weight);
    }

    /// @brief Gives the velocity coefficients of the neighbour cell.
    /// @return Derivatives of the mass flow with respect to the three neighbour velocity components.
    KOKKOS_INLINE_FUNCTION math::Vector3<Real> neighbour_velocity_coefficient() const {
        return normal * (density * area * (Real{1} - owner_weight));
    }
};

namespace detail {

/// @brief Projects a gradient already interpolated at the face onto the nonorthogonal area vector.
/// @tparam Real Floating-point type of the gradient and metrics.
template<class Real>
struct FaceGradientProjection {
    math::Vector3<Real> gradient; ///< Interpolated pressure gradient shared by both pressure terms.

    /// @brief Evaluates the explicit diffusion correction for this face.
    /// @param tx,ty,tz Components of the nonorthogonal area vector.
    /// @return Dot product with the face gradient.
    KOKKOS_INLINE_FUNCTION Real interior(const scalar::diffusion::InteriorFaceContext<Real>&,
                                         Real tx, Real ty, Real tz) const {
        return tx * gradient.x + ty * gradient.y + tz * gradient.z;
    }
};

} // namespace detail

/// @brief Builds a local relation for an inner or MPI interface face without storing any mesh fields.
/// @tparam Real Arithmetic type shared by the metrics and face data.
/// @tparam Flags Device writer for the scalar diffusion diagnostic group.
/// @param metrics Owner-oriented metrics from StencilData::interior<Real, true>().
/// @param density Positive finite density sampled on this face.
/// @param mobility Positive arithmetic interpolation of the cell momentum ratios.
/// @param gradient Finite face pressure gradient interpolated using the same geometric weight.
/// @param flags Scalar diffusion diagnostics for invalid conductance or nonorthogonal data.
/// @return Local flux and frozen coefficients. Discard the result if pressure.conductance is zero.
template<class Real, class Flags>
KOKKOS_INLINE_FUNCTION RhieChowFace<Real> rhie_chow_face(
    const scalar::diffusion::InteriorMetrics<Real>& metrics, Real density, Real mobility,
    math::Vector3<Real> gradient, Flags flags) {
    const auto& c = metrics.context;
    const math::Vector3<Real> normal{c.nx, c.ny, c.nz};
    const auto law = IsotropicDiffusion{UniformCoefficient<Real>{mobility}};
    const auto flux = scalar::diffusion::interior_flux(metrics, law, detail::FaceGradientProjection<Real>{gradient}, flags);
    return {density, c.area, c.owner_weight, normal, flux, mobility * c.area * normal.dot(gradient)};
}

} // namespace krona::transport::incompressible
