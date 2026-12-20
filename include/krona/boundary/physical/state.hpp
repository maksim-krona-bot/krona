#pragma once

#include <krona/boundary/context.hpp>
#include <krona/math/vector3.hpp>

namespace krona::boundary::physical {

/// @brief Cartesian vector used for velocity, normals and directions.
/// @tparam Real Floating-point type of the components.
template<class Real>
using Vector = math::Vector3<Real>;

/// @brief Reads the outward unit normal from a face context.
/// @tparam Real Floating-point type of the face geometry.
/// @param c Context of the boundary face.
/// @return Outward unit normal vector {c.nx, c.ny, c.nz}.
template<class Real>
KOKKOS_INLINE_FUNCTION Vector<Real> normal(const FaceContext<Real>& c) { return {c.nx, c.ny, c.nz}; }

} // namespace krona::boundary::physical