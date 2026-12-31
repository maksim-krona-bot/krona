#include <krona/mesh/generation/curve.hpp>

#include <krona/mpi/error.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace krona::mesh::generation {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr double kRadiusRelTol = 1e-6;
constexpr double kCollinearTol = 1e-12;
constexpr double kOrthoTol = 1e-6;

/// @brief Wraps an angle in radians into `(0, 2*pi]`.
/// @param angle Angle returned by `std::atan2`.
/// @return Equivalent positive sweep angle.
[[nodiscard]] double positive_sweep(double angle) noexcept {
    if (angle <= 0.0)
        angle += kTwoPi;
    return angle;
}

/// @brief Checks that all three Cartesian components of a point or vector are finite.
/// @param v Vector to inspect.
/// @return True when `x`, `y`, and `z` are all finite.
[[nodiscard]] bool is_finite_vec(const Vec3 &v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

CompiledCurve CompiledCurve::make_line(const Vec3 &p0, const Vec3 &p1) noexcept {
    CompiledCurve curve;
    curve.type_ = CurveType::LINE;
    curve.p0_ = p0;
    curve.p1_ = p1;
    return curve;
}

CompiledCurve CompiledCurve::compile(const EdgeCurve &spec, const Vec3 &p0, const Vec3 &p1) {
    mpi::require(is_finite_vec(p0) && is_finite_vec(p1), "Curve endpoints must be finite");
    CompiledCurve curve;
    curve.type_ = spec.type;
    curve.p0_ = p0;
    curve.p1_ = p1;

    switch (spec.type) {
    case CurveType::LINE:
        return curve;
    case CurveType::ARC: {
        mpi::require(spec.point.has_value() != spec.center.has_value(),
                     "Arc edge must specify exactly one of 'point' or 'center'");
        if (spec.point.has_value()) {
            mpi::require(!spec.normal.has_value(),
                         "Arc edge using 'point' must not also specify 'normal'");
            curve.init_arc_from_point(*spec.point);
        } else {
            curve.init_arc_from_center(*spec.center, spec.normal);
        }
        return curve;
    }
    case CurveType::POLYLINE:
        curve.init_polyline(spec.points);
        return curve;
    case CurveType::SPLINE:
        curve.init_spline(spec.points);
        return curve;
    }
    mpi::fatal("Invalid edge curve type");
}

void CompiledCurve::init_arc_from_point(const Vec3 &pm) {
    mpi::require(is_finite_vec(pm), "Arc intermediate point must be finite");
    const Vec3 a = pm - p0_;
    const Vec3 b = p1_ - p0_;
    const double len_a = a.norm();
    const double len_b = b.norm();
    const double len_c = (p1_ - pm).norm();
    mpi::require(len_a > 0.0 && len_b > 0.0 && len_c > 0.0,
                 "Arc endpoints and intermediate point must be distinct");

    const Vec3 normal_raw = a.cross(b);
    const double normal_len = normal_raw.norm();
    mpi::require(std::isfinite(normal_len) && normal_len > kCollinearTol * len_a * len_b,
                 "Arc points are collinear or degenerate; use a straight edge");

    const Vec3 unit_normal = normal_raw / normal_len;
    const double denom = 2.0 * normal_raw.dot(normal_raw);
    const Vec3 offset = (b * a.dot(a) - a * b.dot(b)).cross(normal_raw) / denom;
    arc_center_ = p0_ + offset;
    mpi::require(is_finite_vec(arc_center_), "Computed arc center is not finite");

    const Vec3 v0 = p0_ - arc_center_;
    const Vec3 vm = pm - arc_center_;
    const Vec3 v1 = p1_ - arc_center_;
    arc_r0_ = v0.norm();
    arc_r1_ = v1.norm();
    mpi::require(arc_r0_ > 0.0 && arc_r1_ > 0.0 && std::isfinite(arc_r0_) && std::isfinite(arc_r1_),
                 "Computed arc radius is degenerate");

    arc_e1_ = v0 / arc_r0_;
    arc_e2_ = unit_normal.cross(arc_e1_);
    // Because normal_raw = (pm - p0) x (p1 - p0), traversal p0 -> pm -> p1 is CCW around unit_normal.
    const double theta_m = positive_sweep(std::atan2(vm.dot(arc_e2_), vm.dot(arc_e1_)));
    arc_sweep_ = positive_sweep(std::atan2(v1.dot(arc_e2_), v1.dot(arc_e1_)));
    mpi::require(theta_m > 0.0 && theta_m < arc_sweep_ && arc_sweep_ < kTwoPi,
                 "Computed arc sweep angles are invalid");
}

void CompiledCurve::init_arc_from_center(const Vec3 &center, const std::optional<Vec3> &normal) {
    mpi::require(is_finite_vec(center), "Arc center must be finite");
    const Vec3 v0 = p0_ - center;
    const Vec3 v1 = p1_ - center;
    arc_r0_ = v0.norm();
    arc_r1_ = v1.norm();
    mpi::require(arc_r0_ > 0.0 && arc_r1_ > 0.0 && std::isfinite(arc_r0_) && std::isfinite(arc_r1_),
                 "Arc endpoints must lie at positive distance from center");
    const double max_r = std::max(arc_r0_, arc_r1_);
    mpi::require(std::abs(arc_r0_ - arc_r1_) <= kRadiusRelTol * max_r,
                 "Arc endpoints are not equidistant from the specified center");
    mpi::require((p1_ - p0_).norm() > 0.0, "Arc endpoints must be distinct");

    arc_center_ = center;
    arc_e1_ = v0 / arc_r0_;

    Vec3 unit_normal;
    if (normal.has_value()) {
        mpi::require(is_finite_vec(*normal), "Arc normal must be finite");
        const double n_len = normal->norm();
        mpi::require(n_len > 0.0 && std::isfinite(n_len), "Arc normal must be nonzero");
        unit_normal = (*normal) / n_len;
        const Vec3 u1 = v1 / arc_r1_;
        mpi::require(std::abs(unit_normal.dot(arc_e1_)) <= kOrthoTol &&
                         std::abs(unit_normal.dot(u1)) <= kOrthoTol,
                     "Arc normal must be perpendicular to both endpoint radii");
        const Vec3 raw_e2 = unit_normal.cross(arc_e1_);
        const double e2_len = raw_e2.norm();
        mpi::require(e2_len > 0.0 && std::isfinite(e2_len), "Arc basis is degenerate");
        arc_e2_ = raw_e2 / e2_len;
        arc_sweep_ = positive_sweep(std::atan2(v1.dot(arc_e2_), v1.dot(arc_e1_)));
    } else {
        const Vec3 cross = v0.cross(v1);
        const double cross_len = cross.norm();
        mpi::require(cross_len > 1e-9 * arc_r0_ * arc_r1_,
                     "Arc center leaves a 180-degree arc ambiguous; supply 'normal' or use 'point'");
        unit_normal = cross / cross_len;
        arc_e2_ = unit_normal.cross(arc_e1_);
        arc_sweep_ = std::atan2(v1.dot(arc_e2_), v1.dot(arc_e1_));
    }
    mpi::require(std::isfinite(arc_sweep_) && arc_sweep_ > 0.0 && arc_sweep_ < kTwoPi,
                 "Arc sweep angle must lie strictly inside (0, 2*pi)");
}

void CompiledCurve::init_polyline(const std::vector<Vec3> &interior) {
    knots_.clear();
    knots_.reserve(interior.size() + 2);
    knots_.push_back(p0_);
    for (const auto &pt : interior) {
        mpi::require(is_finite_vec(pt), "Polyline control points must be finite");
        knots_.push_back(pt);
    }
    knots_.push_back(p1_);

    arc_s_.assign(knots_.size(), 0.0);
    double total = 0.0;
    for (std::size_t i = 1; i < knots_.size(); ++i) {
        const double seg = (knots_[i] - knots_[i - 1]).norm();
        mpi::require(std::isfinite(seg) && seg > 0.0, "Polyline has duplicate consecutive points");
        total += seg;
        arc_s_[i] = total;
    }
    mpi::require(std::isfinite(total) && total > 0.0, "Polyline has zero total length");
    for (std::size_t i = 1; i + 1 < arc_s_.size(); ++i)
        arc_s_[i] /= total;
    arc_s_.back() = 1.0;

    if (knots_.size() == 2)
        type_ = CurveType::LINE;
}

void CompiledCurve::init_spline(const std::vector<Vec3> &interior) {
    knots_.clear();
    knots_.reserve(interior.size() + 2);
    knots_.push_back(p0_);
    for (const auto &pt : interior) {
        mpi::require(is_finite_vec(pt), "Spline control points must be finite");
        knots_.push_back(pt);
    }
    knots_.push_back(p1_);

    const std::size_t m = knots_.size() - 1;
    if (m == 1) {
        const double seg = (p1_ - p0_).norm();
        mpi::require(std::isfinite(seg) && seg > 0.0, "Spline endpoints must be distinct");
        type_ = CurveType::LINE;
        return;
    }

    // Chord-length parameterization avoids loops and overshoot on uneven control-point spacing.
    chord_u_.assign(m + 1, 0.0);
    std::vector<double> h(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        h[i] = (knots_[i + 1] - knots_[i]).norm();
        mpi::require(std::isfinite(h[i]) && h[i] > 0.0, "Spline has duplicate consecutive points");
        chord_u_[i + 1] = chord_u_[i] + h[i];
    }

    // Natural cubic spline second derivatives M (M[0] = M[m] = 0) via Thomas algorithm.
    second_d_.assign(m + 1, Vec3{});
    const std::size_t n_int = m - 1;
    std::vector<double> c_prime(n_int, 0.0);
    std::vector<Vec3> d_prime(n_int, Vec3{});
    for (std::size_t k = 0; k < n_int; ++k) {
        const double sub = (k == 0) ? 0.0 : h[k];
        const double diag = 2.0 * (h[k] + h[k + 1]);
        const double sup = (k + 1 == n_int) ? 0.0 : h[k + 1];
        const Vec3 rhs =
            ((knots_[k + 2] - knots_[k + 1]) / h[k + 1] - (knots_[k + 1] - knots_[k]) / h[k]) * 6.0;
        const double denom = (k == 0) ? diag : (diag - sub * c_prime[k - 1]);
        c_prime[k] = sup / denom;
        d_prime[k] = (k == 0) ? (rhs / denom) : ((rhs - d_prime[k - 1] * sub) / denom);
    }
    for (std::size_t k = n_int; k > 0; --k) {
        const std::size_t idx = k - 1;
        second_d_[idx + 1] =
            (k == n_int) ? d_prime[idx] : (d_prime[idx] - second_d_[idx + 2] * c_prime[idx]);
    }

    // Build a bounded cumulative arc-length table for monotone s -> u inversion.
    const std::size_t samples_per_span = std::clamp(std::size_t{16384} / m, std::size_t{4}, std::size_t{64});
    const std::size_t total_samples = m * samples_per_span;
    arc_s_.assign(total_samples + 1, 0.0);
    arc_u_.assign(total_samples + 1, 0.0);
    Vec3 prev = p0_;
    double cumulative = 0.0;
    std::size_t sample_idx = 0;
    for (std::size_t span = 0; span < m; ++span) {
        for (std::size_t step = 1; step <= samples_per_span; ++step) {
            ++sample_idx;
            const double frac = static_cast<double>(step) / static_cast<double>(samples_per_span);
            const double u_val = chord_u_[span] + frac * h[span];
            const Vec3 cur = evaluate_spline_chord(u_val);
            const double ds = (cur - prev).norm();
            mpi::require(std::isfinite(ds), "Spline evaluation produced a nonfinite coordinate");
            cumulative += ds;
            arc_u_[sample_idx] = u_val;
            arc_s_[sample_idx] = cumulative;
            prev = cur;
        }
    }
    mpi::require(std::isfinite(cumulative) && cumulative > 0.0, "Spline has zero total length");
    for (std::size_t i = 1; i + 1 < arc_s_.size(); ++i)
        arc_s_[i] /= cumulative;
    arc_s_.back() = 1.0;
    arc_u_.back() = chord_u_.back();
}

Vec3 CompiledCurve::evaluate_spline_chord(double u) const noexcept {
    if (u <= 0.0)
        return p0_;
    if (u >= chord_u_.back())
        return p1_;
    auto it = std::upper_bound(chord_u_.begin(), chord_u_.end(), u);
    const std::size_t right =
        std::min(static_cast<std::size_t>(it - chord_u_.begin()), chord_u_.size() - 1);
    const std::size_t left = (right > 0) ? (right - 1) : 0;
    const double h = chord_u_[right] - chord_u_[left];
    const double a = (chord_u_[right] - u) / h;
    const double b = (u - chord_u_[left]) / h;
    const double scale = (h * h) / 6.0;
    return knots_[left] * a + knots_[right] * b +
           (second_d_[left] * (a * a * a - a) + second_d_[right] * (b * b * b - b)) * scale;
}

Vec3 CompiledCurve::evaluate(double t, bool reversed) const noexcept {
    const double s = reversed ? (1.0 - t) : t;
    if (s <= 0.0)
        return p0_;
    if (s >= 1.0)
        return p1_;

    switch (type_) {
    case CurveType::LINE:
        return p0_ * (1.0 - s) + p1_ * s;
    case CurveType::ARC: {
        const double angle = arc_sweep_ * s;
        const double radius = arc_r0_ * (1.0 - s) + arc_r1_ * s;
        return arc_center_ + (arc_e1_ * std::cos(angle) + arc_e2_ * std::sin(angle)) * radius;
    }
    case CurveType::POLYLINE: {
        auto it = std::upper_bound(arc_s_.begin(), arc_s_.end(), s);
        const std::size_t right = std::min(static_cast<std::size_t>(it - arc_s_.begin()), arc_s_.size() - 1);
        const std::size_t left = (right > 0) ? (right - 1) : 0;
        const double ds = arc_s_[right] - arc_s_[left];
        const double alpha = (ds > 0.0) ? ((s - arc_s_[left]) / ds) : 0.0;
        return knots_[left] * (1.0 - alpha) + knots_[right] * alpha;
    }
    case CurveType::SPLINE: {
        auto it = std::upper_bound(arc_s_.begin(), arc_s_.end(), s);
        const std::size_t right = std::min(static_cast<std::size_t>(it - arc_s_.begin()), arc_s_.size() - 1);
        const std::size_t left = (right > 0) ? (right - 1) : 0;
        const double ds = arc_s_[right] - arc_s_[left];
        const double alpha = (ds > 0.0) ? ((s - arc_s_[left]) / ds) : 0.0;
        const double u_val = arc_u_[left] * (1.0 - alpha) + arc_u_[right] * alpha;
        return evaluate_spline_chord(u_val);
    }
    }
    return p0_ * (1.0 - s) + p1_ * s;
}

} // namespace krona::mesh::generation
