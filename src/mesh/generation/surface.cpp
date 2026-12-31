#include <krona/mesh/generation/surface.hpp>

#include <krona/mpi/error.hpp>

#include <cmath>
#include <numbers>

namespace krona::mesh::generation {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;

/// @brief Checks that all Cartesian components of a vector are finite.
/// @param v Vector to inspect.
/// @return True when `x`, `y`, and `z` are finite.
[[nodiscard]] bool is_finite_vec(const Vec3 &v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

CompiledSurface CompiledSurface::make_coons() noexcept {
    CompiledSurface surface;
    surface.type_ = SurfaceType::COONS;
    return surface;
}

CompiledSurface CompiledSurface::compile(const FaceSurface &spec) {
    CompiledSurface surface;
    surface.type_ = spec.type;
    if (spec.type == SurfaceType::COONS)
        return surface;

    mpi::require(is_finite_vec(spec.origin), "Surface origin/center must be finite");
    surface.origin_ = spec.origin;

    switch (spec.type) {
    case SurfaceType::COONS:
        return surface;
    case SurfaceType::SPHERE:
        mpi::require(std::isfinite(spec.radius) && spec.radius > 0.0,
                     "Sphere surface radius must be finite and positive");
        surface.radius_ = spec.radius;
        return surface;
    case SurfaceType::CYLINDER: {
        mpi::require(is_finite_vec(spec.axis), "Cylinder surface axis must be finite");
        const double len = spec.axis.norm();
        mpi::require(len > 0.0 && std::isfinite(len), "Cylinder surface axis must be nonzero");
        mpi::require(std::isfinite(spec.radius) && spec.radius > 0.0,
                     "Cylinder surface radius must be finite and positive");
        surface.unit_axis_ = spec.axis / len;
        surface.radius_ = spec.radius;
        return surface;
    }
    case SurfaceType::CONE: {
        mpi::require(is_finite_vec(spec.end_point), "Cone surface end_point must be finite");
        const Vec3 delta = spec.end_point - spec.origin;
        const double len = delta.norm();
        mpi::require(len > 0.0 && std::isfinite(len), "Cone surface endpoints must be distinct");
        mpi::require(std::isfinite(spec.radius) && std::isfinite(spec.end_radius) && spec.radius >= 0.0 &&
                         spec.end_radius >= 0.0 && (spec.radius + spec.end_radius) > 0.0,
                     "Cone surface radii must be finite, nonnegative, and not both zero");
        surface.unit_axis_ = delta / len;
        surface.length_ = len;
        surface.radius_ = spec.radius;
        surface.end_radius_ = spec.end_radius;
        return surface;
    }
    case SurfaceType::REVOLVED: {
        mpi::require(is_finite_vec(spec.axis), "Revolved surface axis must be finite");
        const double len = spec.axis.norm();
        mpi::require(len > 0.0 && std::isfinite(len), "Revolved surface axis must be nonzero");
        mpi::require(std::isfinite(spec.sweep_angle) && std::abs(spec.sweep_angle) > 0.0 &&
                         std::abs(spec.sweep_angle) <= kTwoPi,
                     "Revolved surface sweep angle must be nonzero and within [-2*pi, 2*pi]");
        surface.unit_axis_ = spec.axis / len;
        surface.sweep_angle_ = spec.sweep_angle;
        return surface;
    }
    }
    mpi::fatal("Invalid face surface type");
}

Vec3 CompiledSurface::project(const Vec3 &point) const noexcept {
    switch (type_) {
    case SurfaceType::COONS:
    case SurfaceType::REVOLVED:
        return point;
    case SurfaceType::SPHERE: {
        const Vec3 rel = point - origin_;
        const double dist = rel.norm();
        mpi::require(dist > 0.0 && std::isfinite(dist),
                     "Sphere surface projection encountered a point at the sphere center");
        return origin_ + rel * (radius_ / dist);
    }
    case SurfaceType::CYLINDER: {
        const Vec3 rel = point - origin_;
        const double axial = rel.dot(unit_axis_);
        const Vec3 radial = rel - unit_axis_ * axial;
        const double dist = radial.norm();
        mpi::require(dist > 0.0 && std::isfinite(dist),
                     "Cylinder surface projection encountered a point on the cylinder axis");
        return origin_ + unit_axis_ * axial + radial * (radius_ / dist);
    }
    case SurfaceType::CONE: {
        const Vec3 rel = point - origin_;
        const double axial = rel.dot(unit_axis_);
        const double target_r = radius_ + (end_radius_ - radius_) * (axial / length_);
        mpi::require(std::isfinite(target_r) && target_r >= 0.0,
                     "Cone surface projection moved past the cone apex");
        if (target_r == 0.0)
            return origin_ + unit_axis_ * axial;
        const Vec3 radial = rel - unit_axis_ * axial;
        const double dist = radial.norm();
        mpi::require(dist > 0.0 && std::isfinite(dist),
                     "Cone surface projection encountered a point on the cone axis");
        return origin_ + unit_axis_ * axial + radial * (target_r / dist);
    }
    }
    return point;
}

double CompiledSurface::radial_error(const Vec3 &point) const noexcept {
    switch (type_) {
    case SurfaceType::COONS:
    case SurfaceType::REVOLVED:
        return 0.0;
    case SurfaceType::SPHERE:
        return std::abs((point - origin_).norm() - radius_);
    case SurfaceType::CYLINDER: {
        const Vec3 rel = point - origin_;
        const double axial = rel.dot(unit_axis_);
        const Vec3 radial = rel - unit_axis_ * axial;
        return std::abs(radial.norm() - radius_);
    }
    case SurfaceType::CONE: {
        const Vec3 rel = point - origin_;
        const double axial = rel.dot(unit_axis_);
        const double target_r = radius_ + (end_radius_ - radius_) * (axial / length_);
        const Vec3 radial = rel - unit_axis_ * axial;
        return std::abs(radial.norm() - target_r);
    }
    }
    return 0.0;
}

Vec3 CompiledSurface::evaluate_revolved(double s, double t, const CompiledCurve &meridian,
                                        bool meridian_reversed) const noexcept {
    const Vec3 profile_pt = meridian.evaluate(s, meridian_reversed);
    return rotate_around_axis(profile_pt, origin_, unit_axis_, t * sweep_angle_);
}

} // namespace krona::mesh::generation
