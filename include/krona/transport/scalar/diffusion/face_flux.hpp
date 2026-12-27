#pragma once

#include <krona/boundary/scalar/conditions.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/scalar/diffusion/stencil_data.hpp>
#include <krona/transport/scalar/status.hpp>
#include <krona/transport/detail/correction.hpp>

#include <type_traits>

namespace krona::transport::scalar::diffusion {

/// @brief Identifies coefficient providers that require a geometric face weight in `[0, 1]`.
/// @tparam Coefficient Face coefficient provider type stored in `IsotropicDiffusion`.
template<class Coefficient>
inline constexpr bool needs_geometric_weight = false;

/// @brief Specialization for cell-interpolated coefficients, which require a valid geometric face weight.
/// @tparam View Cell coefficient view.
/// @tparam Interpolation Interpolation rule (harmonic or arithmetic).
template<class View, class Interpolation>
inline constexpr bool needs_geometric_weight<InterpolatedCellCoefficient<View, Interpolation>> = true;

/// @brief Flux from owner to neighbour in the form `conductance * (phi_owner - phi_neighbour) + constant`.
/// @tparam Real Arithmetic type of the flux coefficients.
template<class Real>
struct InteriorFlux {
    Real conductance = 0; ///< Two-point coefficient `a = Gamma * area / normal_distance`.
    Real constant = 0;    ///< Explicit flux from the nonorthogonal gradient projection.
};

/// @brief Evaluates diffusion using already prepared face metrics.
/// @tparam Real Arithmetic type of the metrics and returned flux.
/// @tparam Law Diffusion law with a local coefficient provider.
/// @tparam Correction Projection of the gradient, or NoCorrection.
/// @tparam Flags Device writer for the scalar diagnostic group.
/// @param metrics Face context and geometry. Include the nonorthogonal vector for corrected fluxes.
/// @param law Material law sampled at this face.
/// @param correction Provider of the explicit nonorthogonal increment.
/// @param flags Shared batch diagnostics.
/// @return Conductance and explicit correction flux, or zeros after reporting an error.
template<class Real, class Law, class Correction, class Flags>
KOKKOS_INLINE_FUNCTION InteriorFlux<Real> interior_flux(const InteriorMetrics<Real>& metrics, const Law& law,
                                                        const Correction& correction, Flags flags) {
    const auto& c = metrics.context;
    using Coefficient = std::remove_cvref_t<decltype(law.coefficient)>;
    if constexpr (needs_geometric_weight<Coefficient>) {
        if (!(c.owner_weight >= Real{0} && c.owner_weight <= Real{1})) {
            flags.set(scalar::detail::BadDiffusion);
            return {};
        }
    }
    const Real coefficient = static_cast<Real>(law.coefficient(c));
    const Real a = coefficient * metrics.area_over_distance;
    if (!Kokkos::isfinite(coefficient) || !(coefficient > Real{0}) || !Kokkos::isfinite(a) || !(a > Real{0})) {
        flags.set(scalar::detail::BadDiffusion); return {};
    }
    Real constant = 0;
    if constexpr (transport::detail::corrected<Correction>) {
        if (!(c.owner_weight >= Real{0} && c.owner_weight <= Real{1})) {
            flags.set(scalar::detail::BadCorrection);
            return {};
        }
        const auto& t = metrics.nonorthogonal;
        if (!math::isfinite(t)) {
            flags.set(scalar::detail::BadCorrection);
            return {};
        }
        const Real increment = static_cast<Real>(correction.interior(metrics.context, t.x, t.y, t.z));
        constant = -coefficient*increment;
        if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(constant)) {
            flags.set(scalar::detail::BadCorrection); return {};
        }
    }
    return {a, constant};
}

/// @brief Builds the two-point conductance and optional correction for a face shared by two cells.
/// @tparam Real Arithmetic type of the face flux.
/// @tparam Space Memory space of the borrowed mesh arrays.
/// @tparam Law Diffusion law with a local face coefficient provider.
/// @tparam Correction Gradient projection policy, or `NoCorrection`.
/// @tparam Flags Writable device view for the current assembly batch.
/// @param data Borrowed mesh and optional geometry cache.
/// @param face Local ID of an interior or interface face.
/// @param law Provider of the material coefficient at that face.
/// @param correction Provider of the gradient projection on the nonorthogonal area vector.
/// @param flags Shared batch diagnostics.
/// @param time Time passed to the face providers.
/// @return Conductance and explicit correction flux; zeros when an error flag is set.
template<class Real, class Space, class Law, class Correction, class Flags>
KOKKOS_INLINE_FUNCTION InteriorFlux<Real> interior_flux(const StencilData<Space>& data, LocalIndex face,
                                                        const Law& law, const Correction& correction, Flags flags, Real time) {
    const auto metrics = data.template interior<Real, transport::detail::corrected<Correction>>(face, time);
    return interior_flux(metrics, law, correction, flags);
}

/// @brief Outward boundary flux in the form `owner * phi_owner + constant`.
/// @tparam Real Arithmetic type of the flux coefficients.
template<class Real>
struct AffineFlux {
    Real owner = 0;    ///< Coefficient multiplying the owner cell value.
    Real constant = 0; ///< Contribution independent of the owner cell value.
};

/// @brief Converts a boundary gradient relation into an integrated outward flux.
/// @tparam CorrectionOnly True to subtract the zero-correction base flux and verify the owner slope is unchanged.
/// @tparam Real Arithmetic type of the face flux.
/// @tparam Condition Boundary condition that supplies the affine normal-gradient relation.
/// @tparam Law Diffusion law with a local face coefficient provider.
/// @tparam Correction Policy supplying the boundary reconstruction increment.
/// @tparam Flags Writable device view for the current assembly batch.
/// @param c Boundary face context and evaluation time.
/// @param condition Condition assigned to this boundary patch.
/// @param law Diffusion law providing the face coefficient and outward flux formula.
/// @param correction Policy returning the explicit tangential correction on this face.
/// @param flags Shared batch diagnostics.
/// @return Integrated outward flux coefficients `owner * phi_owner + constant`; zeros on error.
template<bool CorrectionOnly = false, class Real, class Condition, class Law, class Correction, class Flags>
KOKKOS_INLINE_FUNCTION AffineFlux<Real> boundary_flux(const boundary::FaceContext<Real>& c,
                                                      const Condition& condition, const Law& law,
                                                      const Correction& correction, Flags flags) {
    const Real coefficient = static_cast<Real>(law.coefficient(c));
    if (!Kokkos::isfinite(coefficient) || !(coefficient > Real{0})) {
        flags.set(scalar::detail::BadDiffusion); return {};
    }
    const Real increment = static_cast<Real>(correction(c));
    if (!Kokkos::isfinite(increment)) { flags.set(scalar::detail::BadCorrection); return {}; }
    const auto sampled = IsotropicDiffusion{UniformCoefficient<Real>{coefficient}};
    const auto relation = boundary::scalar::make_relation(condition, c, increment, sampled);
    const Real owner = sampled.outward_flux(c, relation.gradient_owner);
    Real constant = sampled.outward_flux(c, relation.gradient_constant);
    if (!Kokkos::isfinite(owner) || owner < Real{0} || !Kokkos::isfinite(constant)) {
        flags.set(scalar::detail::BadBoundary); return {};
    }
    if constexpr (CorrectionOnly) {
        const auto base = boundary::scalar::make_relation(condition, c, Real{0}, sampled);
        if (!Kokkos::isfinite(base.gradient_constant) || relation.gradient_owner != base.gradient_owner) {
            flags.set(scalar::detail::BadCorrection); return {};
        }
        constant = sampled.outward_flux(c, relation.gradient_constant-base.gradient_constant);
    }
    const Real a = CorrectionOnly ? Real{0} : c.area*owner;
    const Real b = c.area*constant;
    if (!Kokkos::isfinite(a) || !Kokkos::isfinite(b)) { flags.set(scalar::detail::BadSystem); return {}; }
    if constexpr (!CorrectionOnly) { if (owner > Real{0}) flags.set(scalar::detail::HasAnchor); }
    return {a, b};
}

} // namespace krona::transport::scalar::diffusion
