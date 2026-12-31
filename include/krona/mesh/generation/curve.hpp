#pragma once

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/vec3.hpp>

#include <vector>

namespace krona::mesh::generation {

/// @brief Precompiled parametric curve evaluator for one directed macro edge on `[0, 1]`.
/// @details Straight edges take an allocation-free fast path. Circular arcs are parameterized
/// by angle (exact arc length); polylines and natural cubic splines are reparameterized by
/// cumulative arc length so block grading stays consistent with physical spacing.
class CompiledCurve {
public:
    /// @brief Creates a straight segment evaluator from `p0` to `p1`.
    /// @param p0 Start vertex coordinate (`t = 0`).
    /// @param p1 End vertex coordinate (`t = 1`).
    /// @return Compiled straight-line curve.
    [[nodiscard]] static CompiledCurve make_line(const Vec3 &p0, const Vec3 &p1) noexcept;

    /// @brief Compiles a configuration curve specification against its physical endpoints.
    /// @param spec Edge curve specification whose `vertices` order matches `(p0, p1)`.
    /// @param p0 Physical coordinate of `spec.vertices[0]` (`t = 0`).
    /// @param p1 Physical coordinate of `spec.vertices[1]` (`t = 1`).
    /// @return Compiled curve evaluator.
    /// @details Terminates via `mpi::fatal()` if curve parameters are incomplete, nonfinite, or degenerate.
    [[nodiscard]] static CompiledCurve compile(const EdgeCurve &spec, const Vec3 &p0, const Vec3 &p1);

    /// @brief Evaluates the curve at normalized parameter `t` in `[0, 1]`.
    /// @param t Parameter along the edge (`0` yields start, `1` yields end).
    /// @param reversed When true, evaluates the curve in the opposite direction using `1 - t`.
    /// @return Physical 3D point on the curve.
    [[nodiscard]] Vec3 evaluate(double t, bool reversed = false) const noexcept;

    /// @brief Reports whether this curve represents a straight line segment.
    /// @return True for `CurveType::LINE`.
    [[nodiscard]] bool is_line() const noexcept { return type_ == CurveType::LINE; }

    /// @brief Returns the curve representation type.
    /// @return Enumerator identifying the active formula.
    [[nodiscard]] CurveType type() const noexcept { return type_; }

    /// @brief Returns the start endpoint coordinate (`t = 0`).
    /// @return Physical start point.
    [[nodiscard]] const Vec3 &start() const noexcept { return p0_; }

    /// @brief Returns the end endpoint coordinate (`t = 1`).
    /// @return Physical end point.
    [[nodiscard]] const Vec3 &end() const noexcept { return p1_; }

private:
    /// @brief Evaluates the compiled natural cubic spline at chord-length parameter `u`.
    /// @param u Chord-length coordinate within `[0, chord_u_.back()]`.
    /// @return Interpolated 3D point.
    [[nodiscard]] Vec3 evaluate_spline_chord(double u) const noexcept;

    /// @brief Compiles circular arc data from three non-collinear points.
    void init_arc_from_point(const Vec3 &pm);

    /// @brief Compiles circular arc data from a center point and optional axis normal.
    void init_arc_from_center(const Vec3 &center, const std::optional<Vec3> &normal);

    /// @brief Compiles an arc-length parameterized polyline through interior points.
    void init_polyline(const std::vector<Vec3> &interior);

    /// @brief Compiles an arc-length parameterized natural cubic spline through interior points.
    void init_spline(const std::vector<Vec3> &interior);

    CurveType type_{CurveType::LINE}; ///< Active curve representation.
    Vec3 p0_{};                       ///< Exact start endpoint (`t = 0`).
    Vec3 p1_{};                       ///< Exact end endpoint (`t = 1`).

    // Circular arc state (valid when type_ == CurveType::ARC).
    Vec3 arc_center_{};       ///< Circle center in 3D space.
    Vec3 arc_e1_{};           ///< Unit radial vector pointing from center toward `p0_`.
    Vec3 arc_e2_{};           ///< Unit tangent vector in the arc plane (`normal.cross(arc_e1_)`).
    double arc_r0_{0.0};      ///< Distance from center to `p0_`.
    double arc_r1_{0.0};      ///< Distance from center to `p1_`.
    double arc_sweep_{0.0};   ///< Signed sweep angle from `arc_e1_` to `p1_` in `(0, 2*pi)`.

    // Polyline and spline state (valid when type_ == POLYLINE or SPLINE).
    std::vector<Vec3> knots_;    ///< Full point sequence `[p0_, interior..., p1_]`.
    std::vector<double> arc_s_;  ///< Normalized cumulative arc length on `[0, 1]`.
    std::vector<double> chord_u_; ///< Cumulative chord-length knot parameters (`SPLINE` only).
    std::vector<Vec3> second_d_; ///< Natural cubic spline second derivatives at `knots_` (`SPLINE` only).
    std::vector<double> arc_u_;  ///< Chord-length value corresponding to each `arc_s_` sample (`SPLINE` only).
};

} // namespace krona::mesh::generation
