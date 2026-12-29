#pragma once

#include <krona/numerics/viscous/types.hpp>

namespace krona::numerics::viscous {

/// @brief Checks that all nine components of a velocity gradient are finite.
/// @tparam R Floating-point scalar type of the gradient.
/// @param g Velocity gradient tensor to inspect.
/// @return True if every derivative entry is finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool isfinite(VelocityGradient<R> g) {
    return Kokkos::isfinite(g.du_dx) && Kokkos::isfinite(g.du_dy) && Kokkos::isfinite(g.du_dz) &&
           Kokkos::isfinite(g.dv_dx) && Kokkos::isfinite(g.dv_dy) && Kokkos::isfinite(g.dv_dz) &&
           Kokkos::isfinite(g.dw_dx) && Kokkos::isfinite(g.dw_dy) && Kokkos::isfinite(g.dw_dz);
}

/// @brief Computes the velocity divergence du/dx + dv/dy + dw/dz.
/// @tparam R Floating-point arithmetic type.
/// @param g Velocity gradient tensor.
/// @return Trace of the velocity gradient.
template<class R>
KOKKOS_INLINE_FUNCTION R divergence(VelocityGradient<R> g) {
    return g.du_dx + g.dv_dy + g.dw_dz;
}

/// @brief Symmetric part of the velocity gradient, including expansion.
/// @tparam R Arithmetic type of the derivatives.
/// @param g Velocity gradient with velocity components in rows.
template<class R>
KOKKOS_INLINE_FUNCTION math::SymmetricTensor3<R> strain_rate(VelocityGradient<R> g) {
    return {g.du_dx, g.dv_dy, g.dw_dz, (g.du_dy + g.dv_dx) / R{2},
            (g.du_dz + g.dw_dx) / R{2}, (g.dv_dz + g.dw_dy) / R{2}};
}

/// @brief Antisymmetric part of the velocity gradient.
/// @tparam R Arithmetic type of the derivatives.
/// @param g Velocity gradient with velocity components in rows.
template<class R>
KOKKOS_INLINE_FUNCTION math::Matrix3<R> rotation_rate(VelocityGradient<R> g) {
    const R xy = (g.du_dy - g.dv_dx) / R{2};
    const R xz = (g.du_dz - g.dw_dx) / R{2};
    const R yz = (g.dv_dz - g.dw_dy) / R{2};
    return {{{R{0}, xy, xz}, {-xy, R{0}, yz}, {-xz, -yz, R{0}}}};
}

/// @brief Computes twice the full contraction S:S.
/// @tparam R Arithmetic type of the derivatives.
/// @param g Velocity gradient.
template<class R>
KOKKOS_INLINE_FUNCTION R strain_magnitude_squared(VelocityGradient<R> g) {
    const auto s = strain_rate(g);
    return R{2} * math::double_contract(s, s);
}

/// @brief Computes twice W:W, equal to the squared vorticity magnitude.
/// @tparam R Arithmetic type of the derivatives.
/// @param g Velocity gradient.
template<class R>
KOKKOS_INLINE_FUNCTION R rotation_magnitude_squared(VelocityGradient<R> g) {
    const auto w = rotation_rate(g);
    return R{4} * (w(0, 1)*w(0, 1) + w(0, 2)*w(0, 2) + w(1, 2)*w(1, 2));
}

/// @brief Computes sqrt(2 S:S).
/// @tparam R Arithmetic type of the derivatives.
/// @param g Velocity gradient.
template<class R>
KOKKOS_INLINE_FUNCTION R strain_magnitude(VelocityGradient<R> g) {
    return Kokkos::sqrt(strain_magnitude_squared(g));
}

/// @brief Computes sqrt(2 W:W).
/// @tparam R Arithmetic type of the derivatives.
/// @param g Velocity gradient.
template<class R>
KOKKOS_INLINE_FUNCTION R rotation_magnitude(VelocityGradient<R> g) {
    return Kokkos::sqrt(rotation_magnitude_squared(g));
}

} // namespace krona::numerics::viscous
