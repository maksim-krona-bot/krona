#pragma once

#include <krona/boundary/context.hpp>
#include <krona/math/vector3.hpp>

namespace krona::boundary {

/// @brief Keeps the tangential gradient and replaces its normal projection.
/// @tparam Real Arithmetic type.
/// @param gradient Owner gradient.
/// @param n Outward unit normal.
/// @param derivative Outward normal derivative of the boundary relation.
/// @return Cartesian gradient on the face.
template<class Real>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> face_gradient(math::Vector3<Real> gradient, 
                                                         math::Vector3<Real> n, 
                                                         Real derivative) {
    return gradient + n * ((derivative - gradient.dot(n)) / n.norm2());
}

/// @brief Recovers a normal derivative from a physical trace at the actual face centroid.
/// @tparam Real Arithmetic type.
/// @param c Geometry with positive projected distance.
/// @param gradient Owner gradient.
/// @param jump Physical face sample minus the owner value.
/// @return Corrected gradient whose projection along the full displacement equals the jump.
template<class Real>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> trace_gradient(const FaceContext<Real>& c, 
                                                          math::Vector3<Real> gradient, 
                                                          Real jump) {
    const math::Vector3<Real> tangent{c.tx, c.ty, c.tz};
    return face_gradient(gradient, {c.nx, c.ny, c.nz}, (jump - gradient.dot(tangent)) / c.distance);
}

} // namespace krona::boundary
