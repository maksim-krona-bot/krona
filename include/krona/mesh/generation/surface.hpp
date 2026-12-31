#pragma once

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/curve.hpp>
#include <krona/mesh/generation/hex.hpp>
#include <krona/mesh/generation/vec3.hpp>

#include <array>

namespace krona::mesh::generation {

/// @brief Precompiled evaluator for a macro face's interior surface geometry.
/// @details `COONS`, `SPHERE`, `CYLINDER`, and `CONE` operate directly on the 2D Coons patch
/// point and are invariant to face `(u, v)` orientation. `REVOLVED` maps `(u, v)` through the
/// face orientation to `(s, theta)` and rotates the canonical meridian curve around its axis.
class CompiledSurface {
public:
    /// @brief Creates the default 2D Coons-patch surface (no projection).
    /// @return Compiled Coons surface.
    [[nodiscard]] static CompiledSurface make_coons() noexcept;

    /// @brief Compiles a configured face surface and validates its parameters.
    /// @param spec Surface specification in canonical perimeter order.
    /// @return Compiled surface evaluator.
    /// @details Terminates via `mpi::fatal()` if radii, axes, or sweep angles are invalid.
    [[nodiscard]] static CompiledSurface compile(const FaceSurface &spec);

    /// @brief Returns the active surface type.
    /// @return Enumerator identifying the surface evaluation rule.
    [[nodiscard]] SurfaceType type() const noexcept { return type_; }

    /// @brief Reports whether this surface uses an unmodified 2D Coons patch.
    /// @return True when `type() == SurfaceType::COONS`.
    [[nodiscard]] bool is_coons() const noexcept { return type_ == SurfaceType::COONS; }

    /// @brief Projects a 2D Coons point onto an analytic surface (`SPHERE`, `CYLINDER`, or `CONE`).
    /// @param point Unprojected point on the Coons patch.
    /// @return Projected point on the analytic surface (returns `point` unchanged for `COONS`).
    /// @details Terminates via `mpi::fatal()` if `point` falls on the sphere center or cylinder axis.
    [[nodiscard]] Vec3 project(const Vec3 &point) const noexcept;

    /// @brief Computes the unsigned Euclidean distance from `point` to an analytic surface.
    /// @param point Physical point to test against `SPHERE`, `CYLINDER`, or `CONE`.
    /// @return Absolute radial distance error (`0` for `COONS` and `REVOLVED`).
    [[nodiscard]] double radial_error(const Vec3 &point) const noexcept;

    /// @brief Evaluates a `REVOLVED` surface at canonical coordinates `(s, t)` in `[0, 1]^2`.
    /// @param s Normalized coordinate along the meridian edge (`vertices[0] -> vertices[1]`).
    /// @param t Normalized coordinate along the circumferential sweep (`vertices[0] -> vertices[3]`).
    /// @param meridian Compiled curve for the face's meridian edge.
    /// @param meridian_reversed True when `meridian` is stored opposite to `vertices[0] -> vertices[1]`.
    /// @return Rotated physical 3D point.
    [[nodiscard]] Vec3 evaluate_revolved(double s, double t, const CompiledCurve &meridian,
                                         bool meridian_reversed) const noexcept;

    /// @brief Returns the signed sweep angle in radians (`REVOLVED` only).
    /// @return Signed rotation angle.
    [[nodiscard]] double sweep_angle() const noexcept { return sweep_angle_; }

    /// @brief Returns the reference origin (`SPHERE` center, `CYLINDER`/`REVOLVED` origin, or `CONE` start).
    /// @return Origin point.
    [[nodiscard]] const Vec3 &origin() const noexcept { return origin_; }

    /// @brief Returns the unit axis direction (`CYLINDER`, `CONE`, and `REVOLVED`).
    /// @return Unit axis vector.
    [[nodiscard]] const Vec3 &unit_axis() const noexcept { return unit_axis_; }

private:
    SurfaceType type_{SurfaceType::COONS}; ///< Active surface evaluation rule.
    Vec3 origin_{};                        ///< Center or axis reference point.
    Vec3 unit_axis_{};                     ///< Normalized axis vector (`CYLINDER`, `CONE`, `REVOLVED`).
    double length_{0.0};                   ///< Axial length from `origin` to `end_point` (`CONE`).
    double radius_{0.0};                   ///< Radius at `origin` (`SPHERE`, `CYLINDER`, `CONE`).
    double end_radius_{0.0};               ///< Radius at `end_point` (`CONE`).
    double sweep_angle_{0.0};              ///< Signed sweep angle in radians (`REVOLVED`).
};

} // namespace krona::mesh::generation
