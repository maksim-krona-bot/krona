#pragma once

#include <krona/transport/turbulence/models/spalart_allmaras/constants.hpp>

namespace krona::transport::turbulence::sa::detail {

/// @brief Keeps a function and its slope together so both use the same branch.
/// @tparam R Floating-point type used in the calculation.
template<class R>
struct Function {
    R value; ///< Function value at q = nu_tilde.
    R slope; ///< q times the derivative with respect to q. This avoids dividing by q near zero.
};

/// @brief Cubes a small number with two multiplications.
/// @tparam R Floating-point type of the input.
/// @param x Number to cube.
/// @return x cubed.
template<class R>
KOKKOS_INLINE_FUNCTION constexpr R cube(R x) { return x * x * x; }

/// @brief Computes the two damping functions for positive q.
/// @tparam R Floating-point type used for the viscosities.
template<class R>
struct Damping {
    R fv1;            ///< Fraction of q that contributes to eddy viscosity.
    Function<R> fv2;  ///< Factor in the wall correction to the rotation rate.
};

/// @brief Evaluates fv1 and fv2 without cubing a large viscosity ratio.
/// @tparam R Floating-point type used for the viscosities.
/// @param q Positive working variable.
/// @param nu Molecular kinematic viscosity.
/// @return The two damping functions and the slope needed for the source.
template<class R>
KOKKOS_INLINE_FUNCTION Damping<R> damping(R q, R nu) {
    // x/y is still q/nu, but neither x nor y exceeds one.
    const R scale = Kokkos::max(q, nu);
    const R x = q / scale;
    const R y = nu / scale;
    const R a = cube(x);
    const R b = cube(Constants<R>::cv1 * y);
    const R fv1 = a / (a + b);
    const R complement = b / (a + b); // Keeps small values that 1 - fv1 would round to zero.
    const R den = y + x * fv1;
    const R fv2 = (y - x * complement) / den;
    const R slope = x * (R{3} * x * fv1 * complement - y) / (den * den);
    return {fv1, {fv2, slope}};
}

/// @brief Changes the diffusion coefficient when q is negative.
/// @tparam R Floating-point type used for the viscosities.
/// @param q Negative working variable.
/// @param nu Molecular kinematic viscosity.
/// @return fn and q times its derivative.
template<class R>
KOKKOS_INLINE_FUNCTION Function<R> negative_diffusion(R q, R nu) {
    const R scale = Kokkos::max(-q, nu);
    const R a = Constants<R>::cn1 * cube(nu / scale);
    const R b = cube(q / scale);
    const R fn = (a + b) / (a - b);
    return {fn, R{6} * a * b / ((a - b) * (a - b))};
}

/// @brief Reduces production at small positive q.
/// @tparam R Floating-point type of the viscosity ratio.
/// @param chi Ratio q/nu.
/// @return ft2 and q times its derivative.
template<class R>
KOKKOS_INLINE_FUNCTION Function<R> trip_factor(R chi) {
    const R exponent = -Constants<R>::ct4 * chi * chi;
    const R ft2 = Constants<R>::ct3 * Kokkos::exp(exponent);
    return {ft2, ft2 == R{0} ? R{0} : R{2} * exponent * ft2};
}

/// @brief Adds the wall correction to the vorticity magnitude.
/// @tparam R Floating-point type of the rates.
/// @param omega Magnitude of the vorticity.
/// @param bar Wall correction and its scaled slope.
/// @return Modified rate and q times its derivative.
template<class R>
KOKKOS_INLINE_FUNCTION Function<R> modified_rotation(R omega, Function<R> bar) {
    constexpr R c2 = Constants<R>::cv2;
    constexpr R c3 = Constants<R>::cv3;
    if (bar.value >= -c2 * omega) return {omega + bar.value, bar.slope};

    // The second branch joins the first one with the same value and slope.
    const R den = (c3 - R{2} * c2) * omega - bar.value;
    const R ratio = omega / den;
    const R factor = (c3 - c2) * ratio;
    return {omega + ratio * (c2 * c2 * omega + c3 * bar.value), factor * factor * bar.slope};
}

/// @brief Computes the wall function and follows the same cap when differentiating it.
/// @tparam R Floating-point type of the rates.
/// @param rate The ratio q / (kappa*d)^2.
/// @param rotation Modified rotation rate and its scaled slope.
/// @return fw and q times its derivative.
template<class R>
KOKKOS_INLINE_FUNCTION Function<R> wall_function(R rate, Function<R> rotation) {
    using C = Constants<R>;
    // At zero rotation the model sets r to its upper bound.
    const bool capped = rotation.value <= rate / C::r_max;
    const R r = capped ? C::r_max : rate / rotation.value;
    const R r5 = cube(r) * r * r;
    const R blend = R{1} - C::cw2 + C::cw2 * r5;
    const R g3 = cube(r * blend);
    constexpr R w3 = cube(C::cw3);
    constexpr R w6 = w3 * w3;
    const R den = g3 * g3 + w6;
    const R fw = r * blend * Kokkos::pow((R{1} + w6) / den, R{1} / R{6});
    if (capped) return {fw, R{0}};

    // Differentiate g = r * blend and fw in ratios so g^6 never gets squared.
    const R growth = (R{1} - C::cw2 + R{6} * C::cw2 * r5) / blend;
    return {fw, fw * (w6 / den) * growth * (R{1} - rotation.slope / rotation.value)};
}

} // namespace krona::transport::turbulence::sa::detail
