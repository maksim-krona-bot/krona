#pragma once

#include <krona/transport/turbulence/models/spalart_allmaras/functions.hpp>

namespace krona::transport::turbulence::sa {

/// @brief The three signed terms on the right of the SA-neg equation.
/// @tparam R Floating-point type used for the source.
template<class R>
struct SourceTerms {
    R production; ///< Production by the mean flow.
    R wall;       ///< Usually removes positive q and always pushes negative q back toward zero.
    R gradient;   ///< Contribution from the squared gradient of q.
    R derivative; ///< Derivative of the sum with flow and gradients held fixed.

    /// @brief Adds the three terms with their signs already included.
    /// @return Source per unit mass before the cell volume is applied.
    KOKKOS_INLINE_FUNCTION R total() const { return production + wall + gradient; }
};

namespace detail {

/// @brief Computes the source and its local derivative from the same intermediate values.
/// @tparam R Floating-point type used for the source.
/// @param q Signed working variable nu_tilde.
/// @param nu Molecular kinematic viscosity.
/// @param d Distance from the cell centre to the nearest wall.
/// @param omega Magnitude of the vorticity.
/// @param gradient_squared Squared length of the gradient of q.
/// @return Signed source terms and the derivative with respect to q.
template<class R>
KOKKOS_INLINE_FUNCTION SourceTerms<R> source_terms(R q, R nu, R d, R omega, R gradient_squared) {
    using C = Constants<R>;
    const R gradient = (C::cb2 / C::sigma) * gradient_squared;
    const R q_over_d = q / d;
    const R wall_scale = q_over_d * q_over_d;

    // At zero both branches give the same source and the same first derivative.
    if (q <= R{0}) {
        const R growth = C::cb1 * (R{1} - C::ct3) * omega;
        return {growth * q, C::cw1 * wall_scale, gradient, growth + R{2} * C::cw1 * (q_over_d / d)};
    }

    const R rate = (q_over_d / d) / (C::kappa * C::kappa);
    const auto fv2 = damping(q, nu).fv2;
    const Function<R> bar{rate * fv2.value, rate * (fv2.value + fv2.slope)};
    const auto rotation = modified_rotation(omega, bar);
    const auto fw = wall_function(rate, rotation);
    const auto ft2 = trip_factor(q / nu);

    const R production = C::cb1 * (R{1} - ft2.value) * rotation.value * q;
    const R wall_factor = C::cb1_over_kappa2 * ft2.value - C::cw1 * fw.value;

    // Each helper returns q*f'(q). The extra q comes from the product rule.
    const R production_derivative = C::cb1 * ((R{1} - ft2.value) * (rotation.value + rotation.slope)
                                              - ft2.slope * rotation.value);
    const R wall_derivative = (q_over_d / d) * (R{2} * wall_factor
                              + C::cb1_over_kappa2 * ft2.slope - C::cw1 * fw.slope);
    return {production, wall_factor * wall_scale, gradient, production_derivative + wall_derivative};
}

} // namespace detail
} // namespace krona::transport::turbulence::sa
