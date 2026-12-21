#pragma once

#include <krona/math/vector3.hpp>

namespace krona::transport::detail {

/// @brief Moves a face-centred context to a quadrature point and assigns its area weight.
/// @tparam Context Face context, optionally with projected owner-to-point geometry.
/// @tparam Point Sample with an offset, area weight and the face's common unit normal.
/// @param context Face-centred context copied and shifted to point.
/// @param point Quadrature sample supplying offset, normal and weight.
/// @return Context moved to the quadrature point with updated normal, area and optional distance/tangent offset.
template<class Context, class Point>
KOKKOS_INLINE_FUNCTION auto point_context(Context context, const Point& point) {
    using Real = decltype(context.area);
    const auto offset = math::cast<Real>(point.offset);
    const auto normal = math::cast<Real>(point.normal);
    context.x += offset.x;
    context.y += offset.y;
    context.z += offset.z;
    context.nx = normal.x;
    context.ny = normal.y;
    context.nz = normal.z;
    context.area = static_cast<Real>(point.weight);
    if constexpr (requires { context.distance; context.tx; }) {
        const Real normal_offset = math::dot(offset, normal);
        const auto tangent = offset - normal * normal_offset;
        context.distance += normal_offset;
        context.tx += tangent.x;
        context.ty += tangent.y;
        context.tz += tangent.z;
    }
    return context;
}

} // namespace krona::transport::detail
