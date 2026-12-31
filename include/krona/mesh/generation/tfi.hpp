#pragma once

#include <krona/mesh/generation/curve.hpp>
#include <krona/mesh/generation/hex.hpp>
#include <krona/mesh/generation/surface.hpp>
#include <krona/mesh/generation/vec3.hpp>

#include <array>
#include <cmath>
#include <limits>

namespace krona::mesh::generation {

/// @brief Borrowed curves and surfaces describing one block's 3D Gordon-Hall TFI map.
/// @details All referenced `CompiledCurve` and `CompiledSurface` objects must outlive this bundle.
struct BlockGeometry {
    std::array<Vec3, 8> corners{};                        ///< Corner coordinates in `HEXA_8` order.
    std::array<const CompiledCurve *, 12> edges{};        ///< Curve evaluator for each local block edge.
    std::array<bool, 12> edge_reversed{};                 ///< True when canonical curve runs opposite the block edge.
    std::array<const CompiledSurface *, 6> faces{};       ///< Surface evaluator for each local block face.
    std::array<hex::FaceOrientation, 6> face_orient{};    ///< Maps block face `(u, v)` onto surface canonical `(s, t)`.
    std::array<std::size_t, 6> face_meridian_edge{};      ///< Local block edge index (`0..11`) for `REVOLVED` faces.
    std::array<bool, 6> face_meridian_reversed{};         ///< True when meridian curve runs opposite canonical `s`.
    bool is_trilinear{true};                              ///< True when all edges are lines and all faces are `COONS`.
};

/// @brief Evaluates straight-edge trilinear and curved Gordon-Hall transfinite block geometry on the host.
class TFI {
public:
    /// @brief Checks the normalized trilinear Jacobian at one parametric point using analytic derivatives.
    /// @param p Eight block corner coordinates in `HEXA_8` order.
    /// @param u Local `xi` coordinate in `[0, 1]`.
    /// @param v Local `eta` coordinate in `[0, 1]`.
    /// @param w Local `zeta` coordinate in `[0, 1]`.
    /// @return True if all derivatives are finite/nonzero and the normalized triple product exceeds `64 * eps`.
    [[nodiscard]] static bool positive_jacobian(const std::array<Vec3, 8> &p, double u, double v,
                                                double w) noexcept {
        // Differentiate the trilinear map along each local axis.
        const Vec3 du = (p[1] - p[0]) * ((1.0 - v) * (1.0 - w)) + (p[2] - p[3]) * (v * (1.0 - w)) +
                        (p[5] - p[4]) * ((1.0 - v) * w) + (p[6] - p[7]) * (v * w);
        const Vec3 dv = (p[3] - p[0]) * ((1.0 - u) * (1.0 - w)) + (p[2] - p[1]) * (u * (1.0 - w)) +
                        (p[7] - p[4]) * ((1.0 - u) * w) + (p[6] - p[5]) * (u * w);
        const Vec3 dw = (p[4] - p[0]) * ((1.0 - u) * (1.0 - v)) + (p[5] - p[1]) * (u * (1.0 - v)) +
                        (p[7] - p[3]) * ((1.0 - u) * v) + (p[6] - p[2]) * (u * v);
        return check_normalized_triple_product(du, dv, dw);
    }

    /// @brief Checks the normalized Jacobian of any straight or curved block at one parametric point.
    /// @param geom Compiled block geometry bundle.
    /// @param u Local `xi` coordinate in `[0, 1]`.
    /// @param v Local `eta` coordinate in `[0, 1]`.
    /// @param w Local `zeta` coordinate in `[0, 1]`.
    /// @return True if the local frame is finite, nondegenerate, and right-handed.
    /// @details Takes the analytic path for trilinear blocks and uses step `1e-6` finite differences
    /// (central inside `[h, 1 - h]`, one-sided at boundaries) for curved blocks.
    [[nodiscard]] static bool positive_jacobian(const BlockGeometry &geom, double u, double v,
                                                double w) noexcept {
        if (geom.is_trilinear)
            return positive_jacobian(geom.corners, u, v, w);

        constexpr double h = 1e-6;
        const auto partial = [&](int axis) -> Vec3 {
            double u0 = u, v0 = v, w0 = w;
            double u1 = u, v1 = v, w1 = w;
            double *c0 = (axis == 0) ? &u0 : ((axis == 1) ? &v0 : &w0);
            double *c1 = (axis == 0) ? &u1 : ((axis == 1) ? &v1 : &w1);
            if (*c0 <= h) {
                *c1 = *c0 + h;
            } else if (*c0 >= 1.0 - h) {
                *c0 = *c1 - h;
            } else {
                *c0 -= h;
                *c1 += h;
            }
            const double span = *c1 - *c0;
            return (interpolate_block(geom, u1, v1, w1) - interpolate_block(geom, u0, v0, w0)) / span;
        };

        return check_normalized_triple_product(partial(0), partial(1), partial(2));
    }

    /// @brief Interpolates a straight edge at `s` in `[0, 1]`.
    /// @param p0 Start endpoint (`s = 0`).
    /// @param p1 End endpoint (`s = 1`).
    /// @param s Normalized coordinate in `[0, 1]`.
    /// @return Interpolated point along the segment.
    [[nodiscard]] static constexpr Vec3 interpolate_edge(const Vec3 &p0, const Vec3 &p1, double s) noexcept {
        return p0 * (1.0 - s) + p1 * s;
    }

    /// @brief Interpolates a bilinear quad at `(u, v)` in `[0, 1]^2`.
    /// @param corners Quad corners in `(0,0), (1,0), (1,1), (0,1)` order.
    /// @param u First local coordinate.
    /// @param v Second local coordinate.
    /// @return Interpolated point on the bilinear quad.
    [[nodiscard]] static constexpr Vec3 interpolate_quad(const std::array<Vec3, 4> &corners, double u,
                                                         double v) noexcept {
        const double n0 = (1.0 - u) * (1.0 - v);
        const double n1 = u * (1.0 - v);
        const double n2 = u * v;
        const double n3 = (1.0 - u) * v;
        return corners[0] * n0 + corners[1] * n1 + corners[2] * n2 + corners[3] * n3;
    }

    /// @brief Interpolates a straight-edge trilinear `HEXA_8` block at `(xi, eta, zeta)` in `[0, 1]^3`.
    /// @param corners Eight corners in CGNS/VTK `HEXA_8` order.
    /// @param xi Local `xi` coordinate in `[0, 1]`.
    /// @param eta Local `eta` coordinate in `[0, 1]`.
    /// @param zeta Local `zeta` coordinate in `[0, 1]`.
    /// @return Interpolated 3D physical point.
    [[nodiscard]] static constexpr Vec3 interpolate_hex(const std::array<Vec3, 8> &corners, double xi,
                                                        double eta, double zeta) noexcept {
        const double omx = 1.0 - xi;
        const double omy = 1.0 - eta;
        const double omz = 1.0 - zeta;

        const double n0 = omx * omy * omz;
        const double n1 = xi * omy * omz;
        const double n2 = xi * eta * omz;
        const double n3 = omx * eta * omz;
        const double n4 = omx * omy * zeta;
        const double n5 = xi * omy * zeta;
        const double n6 = xi * eta * zeta;
        const double n7 = omx * eta * zeta;

        return corners[0] * n0 + corners[1] * n1 + corners[2] * n2 + corners[3] * n3 + corners[4] * n4 +
               corners[5] * n5 + corners[6] * n6 + corners[7] * n7;
    }

    /// @brief Evaluates the 2D Gordon-Hall Coons patch for one local block face at `(u, v)`.
    /// @param geom Compiled block geometry bundle.
    /// @param face Local face index in `[0, 6)`.
    /// @param u Face local first coordinate in `[0, 1]`.
    /// @param v Face local second coordinate in `[0, 1]`.
    /// @return Unprojected Coons patch point interpolated from the four bounding edge curves.
    [[nodiscard]] static Vec3 evaluate_coons_face(const BlockGeometry &geom, std::size_t face, double u,
                                                  double v) noexcept {
        const auto &fe = hex::face_edges[face];
        const auto &fc = hex::faces[face];
        const Vec3 ev0 = geom.edges[fe[0]]->evaluate(u, geom.edge_reversed[fe[0]]);
        const Vec3 ev1 = geom.edges[fe[1]]->evaluate(u, geom.edge_reversed[fe[1]]);
        const Vec3 eu0 = geom.edges[fe[2]]->evaluate(v, geom.edge_reversed[fe[2]]);
        const Vec3 eu1 = geom.edges[fe[3]]->evaluate(v, geom.edge_reversed[fe[3]]);
        const std::array<Vec3, 4> corners = {geom.corners[fc[0]], geom.corners[fc[1]], geom.corners[fc[2]],
                                             geom.corners[fc[3]]};
        return ev0 * (1.0 - v) + ev1 * v + eu0 * (1.0 - u) + eu1 * u - interpolate_quad(corners, u, v);
    }

    /// @brief Evaluates one local block face including any analytic or revolved surface.
    /// @param geom Compiled block geometry bundle.
    /// @param face Local face index in `[0, 6)`.
    /// @param u Face local first coordinate in `[0, 1]`.
    /// @param v Face local second coordinate in `[0, 1]`.
    /// @return Physical 3D point on the face surface.
    [[nodiscard]] static Vec3 evaluate_face(const BlockGeometry &geom, std::size_t face, double u,
                                            double v) noexcept {
        const auto &surface = *geom.faces[face];
        if (surface.type() == SurfaceType::REVOLVED) {
            const auto [s, t] = geom.face_orient[face].map_uv(u, v);
            const std::size_t m_edge = geom.face_meridian_edge[face];
            return surface.evaluate_revolved(s, t, *geom.edges[m_edge], geom.face_meridian_reversed[face]);
        }
        const Vec3 coons = evaluate_coons_face(geom, face, u, v);
        if (surface.is_coons())
            return coons;
        return surface.project(coons);
    }

    /// @brief Evaluates the 3D Gordon-Hall transfinite map for any straight or curved block.
    /// @param geom Compiled block geometry bundle.
    /// @param xi Local `xi` coordinate in `[0, 1]`.
    /// @param eta Local `eta` coordinate in `[0, 1]`.
    /// @param zeta Local `zeta` coordinate in `[0, 1]`.
    /// @return Physical 3D point inside or on the boundary of the block.
    /// @details Computes `P_F - P_E + P_V`, which matches all six boundary surfaces and all twelve
    /// boundary edge curves identically, and reduces to `interpolate_hex()` when `geom.is_trilinear`.
    [[nodiscard]] static Vec3 interpolate_block(const BlockGeometry &geom, double xi, double eta,
                                                double zeta) noexcept {
        if (geom.is_trilinear)
            return interpolate_hex(geom.corners, xi, eta, zeta);

        const double omx = 1.0 - xi;
        const double omy = 1.0 - eta;
        const double omz = 1.0 - zeta;

        // Face projector sum P_F (face indices follow hex::faces / hex::layouts).
        const Vec3 f_z0 = evaluate_face(geom, 0, xi, eta);
        const Vec3 f_y0 = evaluate_face(geom, 1, xi, zeta);
        const Vec3 f_x1 = evaluate_face(geom, 2, eta, zeta);
        const Vec3 f_y1 = evaluate_face(geom, 3, xi, zeta);
        const Vec3 f_x0 = evaluate_face(geom, 4, eta, zeta);
        const Vec3 f_z1 = evaluate_face(geom, 5, xi, eta);
        const Vec3 p_f = f_x0 * omx + f_x1 * xi + f_y0 * omy + f_y1 * eta + f_z0 * omz + f_z1 * zeta;

        // Edge projector sum P_E (edge indices follow hex::edges).
        const auto edge_pt = [&](std::size_t idx, double param) {
            return geom.edges[idx]->evaluate(param, geom.edge_reversed[idx]);
        };
        const Vec3 p_ex = edge_pt(0, xi) * (omy * omz) + edge_pt(1, xi) * (eta * omz) +
                          edge_pt(2, xi) * (omy * zeta) + edge_pt(3, xi) * (eta * zeta);
        const Vec3 p_ey = edge_pt(4, eta) * (omx * omz) + edge_pt(5, eta) * (xi * omz) +
                          edge_pt(6, eta) * (omx * zeta) + edge_pt(7, eta) * (xi * zeta);
        const Vec3 p_ez = edge_pt(8, zeta) * (omx * omy) + edge_pt(9, zeta) * (xi * omy) +
                          edge_pt(10, zeta) * (xi * eta) + edge_pt(11, zeta) * (omx * eta);
        const Vec3 p_e = p_ex + p_ey + p_ez;

        // Vertex projector P_V.
        const Vec3 p_v = interpolate_hex(geom.corners, xi, eta, zeta);
        return p_f - p_e + p_v;
    }

private:
    /// @brief Checks finiteness, positive lengths, and positive normalized triple product.
    /// @param du Tangent vector along `xi`.
    /// @param dv Tangent vector along `eta`.
    /// @param dw Tangent vector along `zeta`.
    /// @return True when the normalized determinant strictly exceeds `64 * epsilon(double)`.
    [[nodiscard]] static bool check_normalized_triple_product(const Vec3 &du, const Vec3 &dv,
                                                              const Vec3 &dw) noexcept {
        const double a = du.norm();
        const double b = dv.norm();
        const double c = dw.norm();
        if (!(a > 0.0 && b > 0.0 && c > 0.0) || !std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c))
            return false;
        const double determinant = (du / a).cross(dv / b).dot(dw / c);
        return std::isfinite(determinant) && determinant > 64.0 * std::numeric_limits<double>::epsilon();
    }
};

} // namespace krona::mesh::generation
