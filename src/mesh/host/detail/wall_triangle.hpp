#pragma once

#include "cell_integration.hpp"

#include <algorithm>

namespace krona::mesh::host::wall_detail {

using geometry_detail::Vec3;
using Coordinate = decltype(Vec3::x);

/// @brief Computes the squared distance to a closed segment, including collapsed edges.
/// @param p Query point.
/// @param a First endpoint.
/// @param b Second endpoint.
/// @return Squared distance to the closest point on the segment.
[[nodiscard]] inline Coordinate segment_squared(Vec3 p, Vec3 a, Vec3 b) noexcept {
    const auto edge = b - a;
    const auto offset = p - a;
    const auto length2 = dot(edge, edge);
    const auto projection = dot(offset, edge);
    if (projection <= 0 || length2 == 0) return dot(offset, offset);
    if (projection >= length2) return dot(p - b, p - b);
    const auto delta = offset - edge * (projection / length2);
    return dot(delta, delta);
}

/// @brief Projects onto a triangle plane inside its edge half-spaces, otherwise checks the edges.
/// @param p Query point.
/// @param a First vertex.
/// @param b Second vertex.
/// @param c Third vertex.
/// @return Squared distance to the closed triangle, including degenerate fan triangles.
[[nodiscard]] inline Coordinate triangle_squared(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
    const auto normal = cross(b - a, c - a);
    // Scale before squaring so the denominator does not grow with the fourth power of mesh length.
    const auto scale = std::max({std::abs(normal.x), std::abs(normal.y), std::abs(normal.z)});
    if (scale > 0) {
        const Vec3 n{normal.x / scale, normal.y / scale, normal.z / scale};
        if (dot(cross(b - a, p - a), n) >= 0 && dot(cross(c - b, p - b), n) >= 0 &&
            dot(cross(a - c, p - c), n) >= 0) {
            const auto height = dot(p - a, n);
            return height * height / dot(n, n);
        }
    }
    return std::min({segment_squared(p, a, b), segment_squared(p, b, c), segment_squared(p, c, a)});
}

} // namespace krona::mesh::host::wall_detail
