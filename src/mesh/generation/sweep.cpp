#include <krona/mesh/generation/sweep.hpp>

#include <krona/mesh/generation/hex.hpp>
#include <krona/mpi/error.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <set>
#include <string>

namespace krona::mesh::generation {
namespace {

constexpr double kDegToRad = std::numbers::pi_v<double> / 180.0;
constexpr double kFullCircleTolDeg = 1e-9;

/// @brief Appends a face to an existing patch with `name`, or creates a new patch.
/// @param cfg Target 3D configuration.
/// @param name Patch name (skipped if empty).
/// @param face Macro face to append.
void add_patch_face(GeneratorConfig &cfg, const std::string &name, const MacroFace &face) {
    if (name.empty())
        return;
    for (auto &patch : cfg.boundaries) {
        if (patch.name == name) {
            patch.faces.push_back(face);
            return;
        }
    }
    cfg.boundaries.push_back({name, {face}});
}

/// @brief Returns a copy of `curve` translated by `delta` and remapped to new vertex indices.
/// @param curve Source profile curve.
/// @param delta Translation vector.
/// @param v0 Translated start vertex ID.
/// @param v1 Translated end vertex ID.
/// @return Translated 3D `EdgeCurve`.
[[nodiscard]] EdgeCurve translate_curve(const EdgeCurve &curve, const Vec3 &delta, std::size_t v0,
                                        std::size_t v1) {
    EdgeCurve out;
    out.vertices = {v0, v1};
    out.type = curve.type;
    if (curve.point.has_value())
        out.point = *curve.point + delta;
    if (curve.center.has_value())
        out.center = *curve.center + delta;
    if (curve.normal.has_value())
        out.normal = *curve.normal;
    out.points.reserve(curve.points.size());
    for (const auto &pt : curve.points)
        out.points.push_back(pt + delta);
    return out;
}

/// @brief Returns a copy of `curve` rotated around `(origin, unit_axis)` by `angle` radians.
/// @param curve Source profile curve.
/// @param origin Point on the rotation axis.
/// @param unit_axis Unit direction of the rotation axis.
/// @param angle Signed rotation angle in radians.
/// @param v0 Rotated start vertex ID.
/// @param v1 Rotated end vertex ID.
/// @return Rotated 3D `EdgeCurve`.
[[nodiscard]] EdgeCurve rotate_curve(const EdgeCurve &curve, const Vec3 &origin, const Vec3 &unit_axis,
                                     double angle, std::size_t v0, std::size_t v1) {
    EdgeCurve out;
    out.vertices = {v0, v1};
    out.type = curve.type;
    if (curve.point.has_value())
        out.point = rotate_around_axis(*curve.point, origin, unit_axis, angle);
    if (curve.center.has_value())
        out.center = rotate_around_axis(*curve.center, origin, unit_axis, angle);
    if (curve.normal.has_value())
        out.normal = rotate_around_axis(*curve.normal, Vec3{}, unit_axis, angle);
    out.points.reserve(curve.points.size());
    for (const auto &pt : curve.points)
        out.points.push_back(rotate_around_axis(pt, origin, unit_axis, angle));
    return out;
}

/// @brief Validates basic structural invariants shared by `extrude_2d()` and `revolve_2d()`.
/// @param profile 2D profile to check.
void validate_profile(const Profile2D &profile) {
    mpi::require(!profile.vertices.empty() && !profile.blocks.empty(),
                 "2D sweep profile needs vertices and blocks");
    mpi::require(std::isfinite(profile.scale) && profile.scale > 0.0,
                 "2D sweep scale must be finite and positive");
    for (const auto &v : profile.vertices) {
        mpi::require(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z),
                     "2D sweep vertex coordinates must be finite");
    }
    const std::size_t num_v = profile.vertices.size();
    for (const auto &blk : profile.blocks) {
        auto sorted = blk.vertices;
        std::sort(sorted.begin(), sorted.end());
        mpi::require(sorted.back() < num_v &&
                         std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
                     "2D sweep block '" + blk.name + "' must reference four distinct valid vertices");
        mpi::require(blk.cells[0] > 0 && blk.cells[1] > 0,
                     "2D sweep block '" + blk.name + "' cell counts must be positive");
    }
    for (const auto &curve : profile.edges) {
        mpi::require(curve.vertices[0] < num_v && curve.vertices[1] < num_v &&
                         curve.vertices[0] != curve.vertices[1],
                     "2D sweep edge curve must reference two distinct valid vertices");
    }
    for (const auto &patch : profile.boundaries) {
        mpi::require(!patch.edges.empty(), "2D sweep boundary patch must contain edges");
        for (const auto &edge : patch.edges) {
            mpi::require(edge[0] < num_v && edge[1] < num_v && edge[0] != edge[1],
                         "2D sweep boundary edge must reference two distinct valid vertices");
        }
    }
}

} // namespace

GeneratorConfig extrude_2d(const Profile2D &profile, const ExtrudeOptions &options) {
    validate_profile(profile);
    mpi::require(std::isfinite(options.vector.x) && std::isfinite(options.vector.y) &&
                     std::isfinite(options.vector.z) && options.vector.norm() > 0.0,
                 "Extrusion vector must be finite and nonzero");
    mpi::require(options.cells > 0, "Extrusion cell count must be positive");

    const std::size_t n_v = profile.vertices.size();
    GeneratorConfig cfg;
    cfg.name = profile.name;
    cfg.scale = profile.scale;
    cfg.vertices.reserve(2 * n_v);
    for (const auto &v : profile.vertices)
        cfg.vertices.push_back(v);
    for (const auto &v : profile.vertices)
        cfg.vertices.push_back(v + options.vector);

    // Duplicate profile edge curves onto both start and end caps.
    cfg.edges.reserve(2 * profile.edges.size());
    for (const auto &curve : profile.edges) {
        cfg.edges.push_back(curve);
        cfg.edges.push_back(
            translate_curve(curve, options.vector, curve.vertices[0] + n_v, curve.vertices[1] + n_v));
    }

    cfg.blocks.reserve(profile.blocks.size());
    for (const auto &qb : profile.blocks) {
        const Vec3 t_u = profile.vertices[qb.vertices[1]] - profile.vertices[qb.vertices[0]];
        const Vec3 t_v = profile.vertices[qb.vertices[3]] - profile.vertices[qb.vertices[0]];
        mpi::require(t_u.cross(t_v).dot(options.vector) > 0.0,
                     "2D block '" + qb.name +
                         "' is inverted relative to extrusion vector; reverse its vertex order");

        MacroBlock blk;
        blk.name = qb.name;
        blk.vertices = {qb.vertices[0],       qb.vertices[1],       qb.vertices[2],       qb.vertices[3],
                        qb.vertices[0] + n_v, qb.vertices[1] + n_v, qb.vertices[2] + n_v, qb.vertices[3] + n_v};
        blk.cells = {qb.cells[0], qb.cells[1], options.cells};
        blk.grading_type = {qb.grading_type[0], qb.grading_type[1], options.grading_type};
        blk.grading = {qb.grading[0], qb.grading[1], options.grading};
        blk.grading_shift = {qb.grading_shift[0], qb.grading_shift[1], options.grading_shift};
        cfg.blocks.push_back(std::move(blk));

        add_patch_face(cfg, options.start_patch,
                       {{qb.vertices[0], qb.vertices[3], qb.vertices[2], qb.vertices[1]}});
        add_patch_face(cfg, options.end_patch,
                       {{qb.vertices[0] + n_v, qb.vertices[1] + n_v, qb.vertices[2] + n_v, qb.vertices[3] + n_v}});
    }

    for (const auto &bp : profile.boundaries) {
        BoundaryPatch patch;
        patch.name = bp.name;
        patch.faces.reserve(bp.edges.size());
        for (const auto &edge : bp.edges)
            patch.faces.push_back({{edge[0], edge[1], edge[1] + n_v, edge[0] + n_v}});
        cfg.boundaries.push_back(std::move(patch));
    }
    return cfg;
}

GeneratorConfig revolve_2d(const Profile2D &profile, const RevolveOptions &options) {
    validate_profile(profile);
    mpi::require(std::isfinite(options.origin.x) && std::isfinite(options.origin.y) &&
                     std::isfinite(options.origin.z),
                 "Revolve origin must be finite");
    Vec3 e1, e2, unit_axis;
    mpi::require(build_orthonormal_basis(options.axis, e1, e2, unit_axis),
                 "Revolve axis must be finite and nonzero");
    mpi::require(std::isfinite(options.angle_deg) && std::abs(options.angle_deg) > 0.0 &&
                     std::abs(options.angle_deg) <= 360.0 + kFullCircleTolDeg,
                 "Revolve angle_deg must be nonzero and within [-360, 360]");

    const double abs_deg = std::min(std::abs(options.angle_deg), 360.0);
    const bool full_circle = std::abs(abs_deg - 360.0) <= kFullCircleTolDeg;
    const double signed_deg = (options.angle_deg > 0.0) ? abs_deg : -abs_deg;
    const double total_rad = signed_deg * kDegToRad;

    // Split sweeps wider than 90 degrees so each sector arc stays well-conditioned and closed 360-degree
    // meshes avoid duplicate vertex references within a single HEXA_8 block.
    std::size_t sectors = 1;
    if (full_circle) {
        sectors = 4;
    } else if (abs_deg > 90.0 + kFullCircleTolDeg) {
        sectors = static_cast<std::size_t>(std::ceil(abs_deg / 90.0));
    }
    mpi::require(options.cells >= sectors,
                 "Revolve cell count must be at least the number of circumferential sectors (" +
                     std::to_string(sectors) + ")");
    if (sectors > 1) {
        mpi::require(options.grading_type == GradingType::UNIFORM,
                     "Multi-sector revolutions (> 90 deg) require uniform circumferential grading");
    }

    const std::size_t n_v = profile.vertices.size();
    const std::size_t n_rings = full_circle ? sectors : (sectors + 1);
    const double sector_rad = total_rad / static_cast<double>(sectors);
    const Vec3 arc_normal = (total_rad > 0.0) ? unit_axis : -unit_axis;

    // Verify all profile vertices lie strictly off the axis of revolution.
    std::vector<Vec3> axis_proj(n_v);
    for (std::size_t i = 0; i < n_v; ++i) {
        const Vec3 rel = profile.vertices[i] - options.origin;
        const double axial = rel.dot(unit_axis);
        const Vec3 radial = rel - unit_axis * axial;
        mpi::require(radial.norm() > 0.0,
                     "Revolve vertex " + std::to_string(i) +
                         " lies on the axis of revolution; use an O-grid primitive for solid axes");
        axis_proj[i] = options.origin + unit_axis * axial;
    }

    std::vector<std::size_t> sector_cells(sectors, options.cells / sectors);
    for (std::size_t k = 0; k < (options.cells % sectors); ++k)
        ++sector_cells[k];

    GeneratorConfig cfg;
    cfg.name = profile.name;
    cfg.scale = profile.scale;
    cfg.vertices.reserve(n_rings * n_v);
    for (std::size_t ring = 0; ring < n_rings; ++ring) {
        const double theta = sector_rad * static_cast<double>(ring);
        for (std::size_t i = 0; i < n_v; ++i)
            cfg.vertices.push_back(rotate_around_axis(profile.vertices[i], options.origin, unit_axis, theta));
    }

    // Replicate curved meridian edges on every ring.
    cfg.edges.reserve(n_rings * profile.edges.size() + sectors * n_v);
    for (std::size_t ring = 0; ring < n_rings; ++ring) {
        const double theta = sector_rad * static_cast<double>(ring);
        const std::size_t offset = ring * n_v;
        for (const auto &curve : profile.edges) {
            cfg.edges.push_back(rotate_curve(curve, options.origin, unit_axis, theta,
                                             curve.vertices[0] + offset, curve.vertices[1] + offset));
        }
    }

    // Emit exact circular arcs along every circumferential sweep edge.
    for (std::size_t sec = 0; sec < sectors; ++sec) {
        const std::size_t next_ring = (sec + 1) % n_rings;
        for (std::size_t i = 0; i < n_v; ++i) {
            EdgeCurve arc;
            arc.vertices = {sec * n_v + i, next_ring * n_v + i};
            arc.type = CurveType::ARC;
            arc.center = axis_proj[i];
            arc.normal = arc_normal;
            cfg.edges.push_back(std::move(arc));
        }
    }

    // Collect unique 2D block edges so each swept face gets one exact REVOLVED surface per sector.
    std::set<hex::EdgeKey> unique_2d_edges;
    for (const auto &qb : profile.blocks) {
        for (std::size_t i = 0; i < 4; ++i)
            unique_2d_edges.insert(hex::edge_key(qb.vertices[i], qb.vertices[(i + 1) % 4]));
    }
    cfg.faces.reserve(sectors * unique_2d_edges.size());
    for (std::size_t sec = 0; sec < sectors; ++sec) {
        const std::size_t off0 = sec * n_v;
        const std::size_t off1 = ((sec + 1) % n_rings) * n_v;
        for (const auto &[ea, eb] : unique_2d_edges) {
            FaceSurface surf;
            surf.vertices = {off0 + ea, off0 + eb, off1 + eb, off1 + ea};
            surf.type = SurfaceType::REVOLVED;
            surf.origin = options.origin;
            surf.axis = unit_axis;
            surf.sweep_angle = sector_rad;
            cfg.faces.push_back(std::move(surf));
        }
    }

    // Emit sector HEXA_8 blocks and optional end caps for partial revolutions.
    cfg.blocks.reserve(sectors * profile.blocks.size());
    for (std::size_t sec = 0; sec < sectors; ++sec) {
        const std::size_t off0 = sec * n_v;
        const std::size_t off1 = ((sec + 1) % n_rings) * n_v;
        const double theta_mid = sector_rad * (static_cast<double>(sec) + 0.5);
        for (const auto &qb : profile.blocks) {
            if (sec == 0) {
                const Vec3 p0 = rotate_around_axis(profile.vertices[qb.vertices[0]], options.origin, unit_axis,
                                                   theta_mid);
                const Vec3 p1 = rotate_around_axis(profile.vertices[qb.vertices[1]], options.origin, unit_axis,
                                                   theta_mid);
                const Vec3 p3 = rotate_around_axis(profile.vertices[qb.vertices[3]], options.origin, unit_axis,
                                                   theta_mid);
                const Vec3 sweep_dir = arc_normal.cross(p0 - options.origin);
                mpi::require((p1 - p0).cross(p3 - p0).dot(sweep_dir) > 0.0,
                             "2D block '" + qb.name +
                                 "' is inverted relative to revolve direction; reverse its vertex order or "
                                 "negate angle_deg");
            }

            MacroBlock blk;
            blk.name = (sectors == 1) ? qb.name : (qb.name + "_sec" + std::to_string(sec));
            blk.vertices = {off0 + qb.vertices[0], off0 + qb.vertices[1],
                            off0 + qb.vertices[2], off0 + qb.vertices[3],
                            off1 + qb.vertices[0], off1 + qb.vertices[1],
                            off1 + qb.vertices[2], off1 + qb.vertices[3]};
            blk.cells = {qb.cells[0], qb.cells[1], sector_cells[sec]};
            blk.grading_type = {qb.grading_type[0], qb.grading_type[1], options.grading_type};
            blk.grading = {qb.grading[0], qb.grading[1], options.grading};
            blk.grading_shift = {qb.grading_shift[0], qb.grading_shift[1], options.grading_shift};
            cfg.blocks.push_back(std::move(blk));
        }
    }

    if (!full_circle) {
        const std::size_t off_end = sectors * n_v;
        for (const auto &qb : profile.blocks) {
            add_patch_face(cfg, options.start_patch,
                           {{qb.vertices[0], qb.vertices[3], qb.vertices[2], qb.vertices[1]}});
            add_patch_face(cfg, options.end_patch,
                           {{off_end + qb.vertices[0], off_end + qb.vertices[1],
                             off_end + qb.vertices[2], off_end + qb.vertices[3]}});
        }
    }

    for (const auto &bp : profile.boundaries) {
        BoundaryPatch patch;
        patch.name = bp.name;
        patch.faces.reserve(sectors * bp.edges.size());
        for (std::size_t sec = 0; sec < sectors; ++sec) {
            const std::size_t off0 = sec * n_v;
            const std::size_t off1 = ((sec + 1) % n_rings) * n_v;
            for (const auto &edge : bp.edges)
                patch.faces.push_back({{off0 + edge[0], off0 + edge[1], off1 + edge[1], off1 + edge[0]}});
        }
        cfg.boundaries.push_back(std::move(patch));
    }
    return cfg;
}

} // namespace krona::mesh::generation
