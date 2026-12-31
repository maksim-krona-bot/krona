#pragma once

#include <cmath>

namespace krona::mesh::generation {

/// @brief Stores a 3D Cartesian point or vector without any device dependency.
/// @details Uses `double` so generated coordinates match CGNS `RealDouble` storage directly.
struct Vec3 {
    double x{0.0}; ///< Cartesian x component.
    double y{0.0}; ///< Cartesian y component.
    double z{0.0}; ///< Cartesian z component.

    /// @brief Creates the zero vector.
    constexpr Vec3() noexcept = default;

    /// @brief Initializes all three Cartesian components.
    /// @param x_ x component.
    /// @param y_ y component.
    /// @param z_ z component.
    constexpr Vec3(double x_, double y_, double z_) noexcept : x(x_), y(y_), z(z_) {}

    /// @brief Negates every component.
    /// @return Opposite vector `(-x, -y, -z)`.
    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }

    /// @brief Adds two vectors component-wise.
    /// @param other Right-hand operand.
    /// @return Component-wise sum.
    [[nodiscard]] constexpr Vec3 operator+(const Vec3 &other) const noexcept {
        return {x + other.x, y + other.y, z + other.z};
    }

    /// @brief Subtracts two vectors component-wise.
    /// @param other Right-hand operand.
    /// @return Component-wise difference.
    [[nodiscard]] constexpr Vec3 operator-(const Vec3 &other) const noexcept {
        return {x - other.x, y - other.y, z - other.z};
    }

    /// @brief Multiplies every component by a scalar.
    /// @param scale Scalar multiplier.
    /// @return Scaled vector.
    [[nodiscard]] constexpr Vec3 operator*(double scale) const noexcept {
        return {x * scale, y * scale, z * scale};
    }

    /// @brief Divides every component by a nonzero scalar.
    /// @param scale Scalar divisor (caller ensures `scale != 0`).
    /// @return Scaled vector.
    [[nodiscard]] constexpr Vec3 operator/(double scale) const noexcept {
        return {x / scale, y / scale, z / scale};
    }

    /// @brief Computes the Euclidean dot product.
    /// @param other Right-hand operand.
    /// @return Scalar product `x*other.x + y*other.y + z*other.z`.
    [[nodiscard]] constexpr double dot(const Vec3 &other) const noexcept {
        return x * other.x + y * other.y + z * other.z;
    }

    /// @brief Computes the right-handed cross product.
    /// @param other Right-hand operand.
    /// @return Cross product vector orthogonal to both inputs.
    [[nodiscard]] constexpr Vec3 cross(const Vec3 &other) const noexcept {
        return {y * other.z - z * other.y, z * other.x - x * other.z, x * other.y - y * other.x};
    }

    /// @brief Computes the squared Euclidean length.
    /// @return `dot(*this)`.
    [[nodiscard]] constexpr double length_sq() const noexcept { return dot(*this); }

    /// @brief Computes the Euclidean length without squaring large components.
    /// @return `std::hypot(x, y, z)`.
    [[nodiscard]] double norm() const noexcept { return std::hypot(x, y, z); }
};

/// @brief Multiplies a vector by a scalar on the left.
/// @param scale Scalar multiplier.
/// @param vec Vector operand.
/// @return Scaled vector.
[[nodiscard]] constexpr Vec3 operator*(double scale, const Vec3 &vec) noexcept { return vec * scale; }

/// @brief Builds a right-handed orthonormal basis `(e1, e2, e3)` with `e3` along `axis`.
/// @param axis Nonzero, finite direction vector.
/// @param e1 Receives the first unit vector perpendicular to `axis`.
/// @param e2 Receives the second unit vector `e3.cross(e1)`.
/// @param e3 Receives the normalized copy of `axis`.
/// @return True if `axis` is finite and has positive length; false otherwise.
[[nodiscard]] inline bool build_orthonormal_basis(const Vec3 &axis, Vec3 &e1, Vec3 &e2, Vec3 &e3) noexcept {
    const double len = axis.norm();
    if (!(len > 0.0) || !std::isfinite(len))
        return false;
    e3 = axis / len;
    // Choose a reference axis least aligned with e3 to avoid near-zero cross products.
    const Vec3 reference = (std::abs(e3.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    const Vec3 tangent = reference.cross(e3);
    const double t_len = tangent.norm();
    if (!(t_len > 0.0) || !std::isfinite(t_len))
        return false;
    e1 = tangent / t_len;
    e2 = e3.cross(e1);
    return true;
}

/// @brief Rotates a point around an axis using Rodrigues' rotation formula.
/// @param point 3D point to rotate.
/// @param origin Point lying on the axis of rotation.
/// @param unit_axis Unit direction vector of the rotation axis.
/// @param angle Signed right-handed rotation angle in radians.
/// @return Rotated 3D point.
[[nodiscard]] inline Vec3 rotate_around_axis(const Vec3 &point, const Vec3 &origin, const Vec3 &unit_axis,
                                             double angle) noexcept {
    const Vec3 rel = point - origin;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double proj = unit_axis.dot(rel);
    return origin + rel * c + unit_axis.cross(rel) * s + unit_axis * (proj * (1.0 - c));
}

} // namespace krona::mesh::generation
