#include <krona/mesh/generation/primitives.hpp>

#include <krona/mesh/generation/hex.hpp>
#include <krona/mpi/error.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>

namespace krona::mesh::generation {
namespace {

constexpr double kInvSqrt2 = 1.0 / std::numbers::sqrt2_v<double>;
constexpr double kInvSqrt3 = 1.0 / std::numbers::sqrt3_v<double>;

/// @brief Appends a face to an existing patch with `name`, or creates the patch if absent.
/// @param cfg Destination configuration.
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

/// @brief Adds a solid cylinder or tapered frustum as a 5-block O-grid.
void append_cylinder(const PrimitiveSpec &spec, GeneratorConfig &cfg) {
    Vec3 e1, e2, e3;
    mpi::require(build_orthonormal_basis(spec.axis, e1, e2, e3),
                 "Cylinder axis must be finite and nonzero");
    mpi::require(std::isfinite(spec.length) && spec.length > 0.0,
                 "Cylinder length must be finite and positive");
    mpi::require(spec.core_fraction > 0.1 && spec.core_fraction < 0.85,
                 "Cylinder core_fraction must lie in (0.1, 0.85)");
    mpi::require(spec.cells_core > 0 && spec.cells_radial > 0 && spec.cells_axial > 0,
                 "Cylinder cell counts must be positive");

    const bool has_uniform_r = spec.radius > 0.0;
    const bool has_taper = spec.radius_start.has_value() || spec.radius_end.has_value();
    mpi::require(has_uniform_r != has_taper,
                 "Cylinder must specify either 'radius' or both 'radius_start' and 'radius_end'");
    double r0 = spec.radius;
    double r1 = spec.radius;
    if (has_taper) {
        mpi::require(spec.radius_start.has_value() && spec.radius_end.has_value(),
                     "Tapered cylinder requires both 'radius_start' and 'radius_end'");
        r0 = *spec.radius_start;
        r1 = *spec.radius_end;
    }
    mpi::require(std::isfinite(r0) && std::isfinite(r1) && r0 > 0.0 && r1 > 0.0,
                 "Cylinder radii must be finite and positive");

    const Vec3 c0 = spec.origin;
    const Vec3 c1 = spec.origin + e3 * spec.length;
    const std::size_t base = cfg.vertices.size();

    // Vertices at 45, 135, 225, 315 degrees: inner0 [0..3], outer0 [4..7], inner1 [8..11], outer1 [12..15].
    constexpr std::array<double, 4> cos_a = {kInvSqrt2, -kInvSqrt2, -kInvSqrt2, kInvSqrt2};
    constexpr std::array<double, 4> sin_a = {kInvSqrt2, kInvSqrt2, -kInvSqrt2, -kInvSqrt2};
    const auto ring = [&](const Vec3 &center, double r) {
        for (std::size_t q = 0; q < 4; ++q)
            cfg.vertices.push_back(center + (e1 * cos_a[q] + e2 * sin_a[q]) * r);
    };
    ring(c0, spec.core_fraction * r0);
    ring(c0, r0);
    ring(c1, spec.core_fraction * r1);
    ring(c1, r1);

    const auto in0 = [base](std::size_t q) { return base + q; };
    const auto out0 = [base](std::size_t q) { return base + 4 + q; };
    const auto in1 = [base](std::size_t q) { return base + 8 + q; };
    const auto out1 = [base](std::size_t q) { return base + 12 + q; };

    // Core block.
    MacroBlock core;
    core.name = spec.name + "_core";
    core.vertices = {in0(0), in0(1), in0(2), in0(3), in1(0), in1(1), in1(2), in1(3)};
    core.cells = {spec.cells_core, spec.cells_core, spec.cells_axial};
    core.grading_type = {GradingType::UNIFORM, GradingType::UNIFORM, spec.axial_grading_type};
    core.grading = {1.0, 1.0, spec.axial_grading};
    core.grading_shift = {1.0, 1.0, spec.axial_grading_shift};
    cfg.blocks.push_back(std::move(core));
    add_patch_face(cfg, spec.start_patch, {{in0(0), in0(3), in0(2), in0(1)}});
    add_patch_face(cfg, spec.end_patch, {{in1(0), in1(1), in1(2), in1(3)}});

    const bool is_cone = (std::abs(r0 - r1) > 0.0);
    for (std::size_t q = 0; q < 4; ++q) {
        const std::size_t q1 = (q + 1) % 4;

        MacroBlock quad;
        quad.name = spec.name + "_q" + std::to_string(q);
        quad.vertices = {in0(q), out0(q), out0(q1), in0(q1), in1(q), out1(q), out1(q1), in1(q1)};
        quad.cells = {spec.cells_radial, spec.cells_core, spec.cells_axial};
        quad.grading_type = {spec.radial_grading_type, GradingType::UNIFORM, spec.axial_grading_type};
        quad.grading = {spec.radial_grading, 1.0, spec.axial_grading};
        quad.grading_shift = {spec.radial_grading_shift, 1.0, spec.axial_grading_shift};
        cfg.blocks.push_back(std::move(quad));

        EdgeCurve arc0;
        arc0.vertices = {out0(q), out0(q1)};
        arc0.type = CurveType::ARC;
        arc0.center = c0;
        arc0.normal = e3;
        cfg.edges.push_back(std::move(arc0));

        EdgeCurve arc1;
        arc1.vertices = {out1(q), out1(q1)};
        arc1.type = CurveType::ARC;
        arc1.center = c1;
        arc1.normal = e3;
        cfg.edges.push_back(std::move(arc1));

        FaceSurface wall;
        wall.vertices = {out0(q), out0(q1), out1(q1), out1(q)};
        if (is_cone) {
            wall.type = SurfaceType::CONE;
            wall.origin = c0;
            wall.end_point = c1;
            wall.radius = r0;
            wall.end_radius = r1;
        } else {
            wall.type = SurfaceType::CYLINDER;
            wall.origin = c0;
            wall.axis = e3;
            wall.radius = r0;
        }
        cfg.faces.push_back(std::move(wall));

        add_patch_face(cfg, spec.start_patch, {{in0(q), in0(q1), out0(q1), out0(q)}});
        add_patch_face(cfg, spec.end_patch, {{in1(q), out1(q), out1(q1), in1(q1)}});
        add_patch_face(cfg, spec.wall_patch, {{out0(q), out0(q1), out1(q1), out1(q)}});
    }
}

/// @brief Adds a 4-block annular pipe, or a circular cylinder inside a rectangular channel.
void append_annulus(const PrimitiveSpec &spec, GeneratorConfig &cfg) {
    Vec3 e1, e2, e3;
    mpi::require(build_orthonormal_basis(spec.axis, e1, e2, e3),
                 "Annulus axis must be finite and nonzero");
    mpi::require(std::isfinite(spec.length) && spec.length > 0.0,
                 "Annulus length must be finite and positive");
    mpi::require(std::isfinite(spec.inner_radius) && spec.inner_radius > 0.0,
                 "Annulus inner_radius must be finite and positive");
    mpi::require(spec.outer_radius.has_value() != spec.outer_rect.has_value(),
                 "Annulus must specify exactly one of 'outer_radius' or 'outer_size'");
    mpi::require(spec.cells_core > 0 && spec.cells_radial > 0 && spec.cells_axial > 0,
                 "Annulus cell counts must be positive");

    const bool rect_outer = spec.outer_rect.has_value();
    if (rect_outer) {
        const auto [lx, ly] = *spec.outer_rect;
        mpi::require(std::isfinite(lx) && std::isfinite(ly) && 0.5 * lx > spec.inner_radius &&
                         0.5 * ly > spec.inner_radius,
                     "Annulus outer_size half-extents must strictly exceed inner_radius");
    } else {
        mpi::require(std::isfinite(*spec.outer_radius) && *spec.outer_radius > spec.inner_radius,
                     "Annulus outer_radius must strictly exceed inner_radius");
    }

    const Vec3 c0 = spec.origin;
    const Vec3 c1 = spec.origin + e3 * spec.length;
    const std::size_t base = cfg.vertices.size();

    constexpr std::array<double, 4> cos_a = {kInvSqrt2, -kInvSqrt2, -kInvSqrt2, kInvSqrt2};
    constexpr std::array<double, 4> sin_a = {kInvSqrt2, kInvSqrt2, -kInvSqrt2, -kInvSqrt2};
    const auto push_inner = [&](const Vec3 &center) {
        for (std::size_t q = 0; q < 4; ++q)
            cfg.vertices.push_back(center + (e1 * cos_a[q] + e2 * sin_a[q]) * spec.inner_radius);
    };
    const auto push_outer = [&](const Vec3 &center) {
        if (rect_outer) {
            const double hx = 0.5 * (*spec.outer_rect)[0];
            const double hy = 0.5 * (*spec.outer_rect)[1];
            constexpr std::array<double, 4> sx = {1.0, -1.0, -1.0, 1.0};
            constexpr std::array<double, 4> sy = {1.0, 1.0, -1.0, -1.0};
            for (std::size_t q = 0; q < 4; ++q)
                cfg.vertices.push_back(center + e1 * (sx[q] * hx) + e2 * (sy[q] * hy));
        } else {
            for (std::size_t q = 0; q < 4; ++q)
                cfg.vertices.push_back(center + (e1 * cos_a[q] + e2 * sin_a[q]) * (*spec.outer_radius));
        }
    };
    push_inner(c0);
    push_outer(c0);
    push_inner(c1);
    push_outer(c1);

    const auto in0 = [base](std::size_t q) { return base + q; };
    const auto out0 = [base](std::size_t q) { return base + 4 + q; };
    const auto in1 = [base](std::size_t q) { return base + 8 + q; };
    const auto out1 = [base](std::size_t q) { return base + 12 + q; };

    for (std::size_t q = 0; q < 4; ++q) {
        const std::size_t q1 = (q + 1) % 4;
        MacroBlock quad;
        quad.name = spec.name + "_q" + std::to_string(q);
        quad.vertices = {in0(q), out0(q), out0(q1), in0(q1), in1(q), out1(q), out1(q1), in1(q1)};
        quad.cells = {spec.cells_radial, spec.cells_core, spec.cells_axial};
        quad.grading_type = {spec.radial_grading_type, GradingType::UNIFORM, spec.axial_grading_type};
        quad.grading = {spec.radial_grading, 1.0, spec.axial_grading};
        quad.grading_shift = {spec.radial_grading_shift, 1.0, spec.axial_grading_shift};
        cfg.blocks.push_back(std::move(quad));

        // Inner circular arcs and cylinder face.
        EdgeCurve iarc0;
        iarc0.vertices = {in0(q), in0(q1)};
        iarc0.type = CurveType::ARC;
        iarc0.center = c0;
        iarc0.normal = e3;
        cfg.edges.push_back(std::move(iarc0));

        EdgeCurve iarc1;
        iarc1.vertices = {in1(q), in1(q1)};
        iarc1.type = CurveType::ARC;
        iarc1.center = c1;
        iarc1.normal = e3;
        cfg.edges.push_back(std::move(iarc1));

        FaceSurface inner_surf;
        inner_surf.vertices = {in0(q), in0(q1), in1(q1), in1(q)};
        inner_surf.type = SurfaceType::CYLINDER;
        inner_surf.origin = c0;
        inner_surf.axis = e3;
        inner_surf.radius = spec.inner_radius;
        cfg.faces.push_back(std::move(inner_surf));

        if (!rect_outer) {
            EdgeCurve oarc0;
            oarc0.vertices = {out0(q), out0(q1)};
            oarc0.type = CurveType::ARC;
            oarc0.center = c0;
            oarc0.normal = e3;
            cfg.edges.push_back(std::move(oarc0));

            EdgeCurve oarc1;
            oarc1.vertices = {out1(q), out1(q1)};
            oarc1.type = CurveType::ARC;
            oarc1.center = c1;
            oarc1.normal = e3;
            cfg.edges.push_back(std::move(oarc1));

            FaceSurface outer_surf;
            outer_surf.vertices = {out0(q), out0(q1), out1(q1), out1(q)};
            outer_surf.type = SurfaceType::CYLINDER;
            outer_surf.origin = c0;
            outer_surf.axis = e3;
            outer_surf.radius = *spec.outer_radius;
            cfg.faces.push_back(std::move(outer_surf));
        }

        add_patch_face(cfg, spec.start_patch, {{in0(q), in0(q1), out0(q1), out0(q)}});
        add_patch_face(cfg, spec.end_patch, {{in1(q), out1(q), out1(q1), in1(q1)}});
        add_patch_face(cfg, spec.inner_patch, {{in0(q), in1(q), in1(q1), in0(q1)}});
        add_patch_face(cfg, spec.outer_patch, {{out0(q), out0(q1), out1(q1), out1(q)}});
    }
}

/// @brief Adds the 6 frustum shell blocks connecting an inner cube/sphere to an outer sphere/box.
void append_cube_sphere_shell(const PrimitiveSpec &spec, GeneratorConfig &cfg, bool has_core,
                              double inner_r, bool inner_spherical, double outer_r, bool outer_box) {
    const std::size_t base = cfg.vertices.size();
    const Vec3 c = spec.origin;

    // 8 corners in HEXA_8 order: (-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,-)...
    constexpr std::array<std::array<double, 3>, 8> signs = {
        {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}};
    const double inner_coord = inner_r * kInvSqrt3;
    for (const auto &s : signs)
        cfg.vertices.push_back(c + Vec3{s[0], s[1], s[2]} * inner_coord);
    if (outer_box) {
        const auto [lx, ly, lz] = *spec.outer_box;
        for (const auto &s : signs)
            cfg.vertices.push_back(c + Vec3{s[0] * 0.5 * lx, s[1] * 0.5 * ly, s[2] * 0.5 * lz});
    } else {
        const double outer_coord = outer_r * kInvSqrt3;
        for (const auto &s : signs)
            cfg.vertices.push_back(c + Vec3{s[0], s[1], s[2]} * outer_coord);
    }

    const auto in_v = [base](std::size_t i) { return base + i; };
    const auto out_v = [base](std::size_t i) { return base + 8 + i; };

    if (has_core) {
        MacroBlock core;
        core.name = spec.name + "_core";
        core.vertices = {in_v(0), in_v(1), in_v(2), in_v(3), in_v(4), in_v(5), in_v(6), in_v(7)};
        core.cells = {spec.cells_core, spec.cells_core, spec.cells_core};
        cfg.blocks.push_back(std::move(core));
    }

    // 12 great-circle arcs (minor arcs of ~70.5 deg) on each spherical layer.
    for (const auto &e : hex::edges) {
        if (inner_spherical) {
            EdgeCurve arc;
            arc.vertices = {in_v(e.first), in_v(e.second)};
            arc.type = CurveType::ARC;
            arc.center = c;
            cfg.edges.push_back(std::move(arc));
        }
        if (!outer_box) {
            EdgeCurve arc;
            arc.vertices = {out_v(e.first), out_v(e.second)};
            arc.type = CurveType::ARC;
            arc.center = c;
            cfg.edges.push_back(std::move(arc));
        }
    }

    for (std::size_t f = 0; f < 6; ++f) {
        const auto &of = hex::outward_faces[f];
        MacroBlock shell;
        shell.name = spec.name + "_shell" + std::to_string(f);
        shell.vertices = {in_v(of[0]),  in_v(of[1]),  in_v(of[2]),  in_v(of[3]),
                          out_v(of[0]), out_v(of[1]), out_v(of[2]), out_v(of[3])};
        shell.cells = {spec.cells_core, spec.cells_core, spec.cells_radial};
        shell.grading_type = {GradingType::UNIFORM, GradingType::UNIFORM, spec.radial_grading_type};
        shell.grading = {1.0, 1.0, spec.radial_grading};
        shell.grading_shift = {1.0, 1.0, spec.radial_grading_shift};
        cfg.blocks.push_back(std::move(shell));

        if (inner_spherical) {
            FaceSurface inner_surf;
            inner_surf.vertices = {in_v(of[0]), in_v(of[1]), in_v(of[2]), in_v(of[3])};
            inner_surf.type = SurfaceType::SPHERE;
            inner_surf.origin = c;
            inner_surf.radius = inner_r;
            cfg.faces.push_back(std::move(inner_surf));
            add_patch_face(cfg, spec.inner_patch, {{in_v(of[0]), in_v(of[3]), in_v(of[2]), in_v(of[1])}});
        }
        if (!outer_box) {
            FaceSurface outer_surf;
            outer_surf.vertices = {out_v(of[0]), out_v(of[1]), out_v(of[2]), out_v(of[3])};
            outer_surf.type = SurfaceType::SPHERE;
            outer_surf.origin = c;
            outer_surf.radius = outer_r;
            cfg.faces.push_back(std::move(outer_surf));
        }
        const std::string &o_name = has_core ? spec.wall_patch : spec.outer_patch;
        add_patch_face(cfg, o_name, {{out_v(of[0]), out_v(of[1]), out_v(of[2]), out_v(of[3])}});
    }
}

/// @brief Adds a solid sphere as a 7-block O-grid.
void append_sphere(const PrimitiveSpec &spec, GeneratorConfig &cfg) {
    mpi::require(std::isfinite(spec.radius) && spec.radius > 0.0,
                 "Sphere radius must be finite and positive");
    mpi::require(spec.core_fraction > 0.1 && spec.core_fraction < 0.85,
                 "Sphere core_fraction must lie in (0.1, 0.85)");
    mpi::require(spec.cells_core > 0 && spec.cells_radial > 0,
                 "Sphere cell counts must be positive");
    append_cube_sphere_shell(spec, cfg, true, spec.core_fraction * spec.radius, false, spec.radius, false);
}

/// @brief Adds a 6-block spherical shell or a sphere inside a rectangular box.
void append_spherical_shell(const PrimitiveSpec &spec, GeneratorConfig &cfg) {
    mpi::require(std::isfinite(spec.inner_radius) && spec.inner_radius > 0.0,
                 "Spherical shell inner_radius must be finite and positive");
    mpi::require(spec.outer_radius.has_value() != spec.outer_box.has_value(),
                 "Spherical shell must specify exactly one of 'outer_radius' or 'outer_size'");
    mpi::require(spec.cells_core > 0 && spec.cells_radial > 0,
                 "Spherical shell cell counts must be positive");

    const bool outer_box = spec.outer_box.has_value();
    if (outer_box) {
        const auto [lx, ly, lz] = *spec.outer_box;
        mpi::require(std::isfinite(lx) && std::isfinite(ly) && std::isfinite(lz) &&
                         0.5 * lx > spec.inner_radius && 0.5 * ly > spec.inner_radius &&
                         0.5 * lz > spec.inner_radius,
                     "Spherical shell outer_size half-extents must strictly exceed inner_radius");
        append_cube_sphere_shell(spec, cfg, false, spec.inner_radius, true, 0.0, true);
    } else {
        mpi::require(std::isfinite(*spec.outer_radius) && *spec.outer_radius > spec.inner_radius,
                     "Spherical shell outer_radius must strictly exceed inner_radius");
        append_cube_sphere_shell(spec, cfg, false, spec.inner_radius, true, *spec.outer_radius, false);
    }
}

} // namespace

void append_primitive(const PrimitiveSpec &spec, GeneratorConfig &target) {
    mpi::require(std::isfinite(spec.origin.x) && std::isfinite(spec.origin.y) &&
                     std::isfinite(spec.origin.z),
                 "Primitive origin/center must be finite");
    switch (spec.type) {
    case PrimitiveType::CYLINDER:
        append_cylinder(spec, target);
        return;
    case PrimitiveType::ANNULUS:
        append_annulus(spec, target);
        return;
    case PrimitiveType::SPHERE:
        append_sphere(spec, target);
        return;
    case PrimitiveType::SPHERICAL_SHELL:
        append_spherical_shell(spec, target);
        return;
    }
    mpi::fatal("Invalid primitive type");
}

GeneratorConfig build_primitives(const std::string &name, double scale,
                                 const std::vector<PrimitiveSpec> &specs) {
    mpi::require(!specs.empty(), "At least one primitive specification is required");
    mpi::require(std::isfinite(scale) && scale > 0.0, "Mesh scale must be finite and positive");
    GeneratorConfig cfg;
    cfg.name = name;
    cfg.scale = scale;
    for (const auto &spec : specs)
        append_primitive(spec, cfg);
    return cfg;
}

} // namespace krona::mesh::generation
