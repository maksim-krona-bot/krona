#pragma once

#include <krona/math/vector3.hpp>

namespace krona::transport::scalar::diffusion::detail {

/// @brief Computes the owner interpolation weight from the two cell centres and the face plane.
/// @tparam Real Floating-point type used for the geometry calculation.
/// @param owner_to_face Vector from the owner cell centroid to the face centroid.
/// @param normal Unit face normal pointing from owner to neighbour.
/// @param height Projected owner-to-neighbour centre separation along `normal`.
/// @return Owner weight `(height - dot(owner_to_face, normal)) / height`.
/// @details The neighbour's projected distance is `height - dot(owner_to_face, normal)`.
template<class Real>
KOKKOS_INLINE_FUNCTION Real geometric_owner_weight(
    math::Vector3<Real> owner_to_face, math::Vector3<Real> normal, Real height) {
    return (height - owner_to_face.dot(normal)) / height;
}

/// @brief Computes the nonorthogonal part of the outward area vector.
/// @tparam Real Floating-point type used for the geometry calculation.
/// @param displacement Vector from the owner centroid to the neighbour centroid.
/// @param normal Unit face normal pointing from owner to neighbour.
/// @param area Face area.
/// @param height Projected owner-to-neighbour centre separation along `normal`.
/// @return Area vector residual `area * (normal - displacement * (|normal|^2 / height))`.
/// @details Keeps `normal.norm2()` in the formula to match the mesh cache's rounding.
template<class Real>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> nonorthogonal_area(
    math::Vector3<Real> displacement, math::Vector3<Real> normal, Real area, Real height) {
    return area * (normal - displacement * (normal.norm2() / height));
}

} // namespace krona::transport::scalar::diffusion::detail
