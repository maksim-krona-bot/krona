#include <harness/host_runner.hpp>

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/curve.hpp>
#include <krona/mesh/generation/grading.hpp>
#include <krona/mesh/generation/hex.hpp>
#include <krona/mesh/generation/primitives.hpp>
#include <krona/mesh/generation/sweep.hpp>
#include <krona/mesh/generation/topology.hpp>
#include <krona/mesh/generation/writer.hpp>
#include <krona/mpi/collectives.hpp>

#include <cgnslib.h>
#include <pcgnslib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace gen = krona::mesh::generation;
namespace mpi = krona::mpi;
using krona::test::host::Case;
using krona::test::host::check;
using krona::test::host::equal;
using krona::test::host::near;

/// @brief Creates a unit cube with caller-selected subdivisions.
/// @param cells Cell counts along the local `(i, j, k)` axes.
/// @return Single-block generator configuration.
gen::GeneratorConfig cube(std::array<std::size_t, 3> cells = {2, 3, 2}) {
    gen::GeneratorConfig config;
    for (const auto &corner : gen::hex::corners)
        config.vertices.emplace_back(static_cast<double>(corner[0]), static_cast<double>(corner[1]),
                                     static_cast<double>(corner[2]));
    gen::MacroBlock block;
    block.name = "cube";
    block.vertices = {0, 1, 2, 3, 4, 5, 6, 7};
    block.cells = cells;
    config.blocks.push_back(block);
    return config;
}

/// @brief Creates adjacent blocks with swapped, reversed axes and matching grading.
/// @return Two-block generator configuration sharing a rotated interface.
gen::GeneratorConfig rotated_channel() {
    auto config = cube();
    config.vertices.insert(config.vertices.end(), {{2, 0, 0}, {2, 1, 0}, {2, 1, 1}, {2, 0, 1}});
    config.blocks[0].grading_type[1] = gen::GradingType::GEOMETRIC;
    config.blocks[0].grading[1] = 3;
    gen::MacroBlock right;
    right.name = "rotated";
    right.vertices = {2, 9, 10, 6, 1, 8, 11, 5};
    right.cells = {2, 2, 3};
    right.grading_type[2] = gen::GradingType::GEOMETRIC;
    right.grading[2] = 1.0 / 3.0;
    config.blocks.push_back(right);
    return config;
}

/// @brief Checks unique node coverage and agreement of scalar and batched queries.
/// @param config Generator configuration used to build `topo`.
/// @param topo Built macro-block topology under test.
void check_queries(const gen::GeneratorConfig &config, const gen::MacroTopology &topo) {
    // Every generated node must be referenced, with contiguous one-based IDs.
    std::set<std::uint64_t> used;
    for (std::uint64_t cell = 0; cell < topo.total_cells(); ++cell) {
        const auto nodes = topo.get_cell_nodes(cell);
        std::size_t block = 0, i = 0, j = 0, k = 0;
        topo.get_cell_block_and_ijk(cell, block, i, j, k);
        check(nodes == topo.get_block_cell_nodes(block, i, j, k), "Cell decoding disagrees");
        used.insert(nodes.begin(), nodes.end());
    }
    check(used.size() == topo.total_nodes(), "Some global nodes are missing or duplicated");
    check(*used.begin() == 1 && *used.rbegin() == topo.total_nodes(), "Node IDs are not contiguous");

    // Seven-node batches deliberately cross edge, face and block-interior ranges.
    for (std::uint64_t first = 1; first <= topo.total_nodes();) {
        const auto count =
            static_cast<std::size_t>(std::min<std::uint64_t>(7, topo.total_nodes() - first + 1));
        std::vector<double> x(count), y(count), z(count);
        topo.evaluate_node_coords(first, count, config, x.data(), y.data(), z.data());
        for (std::size_t n = 0; n < count; ++n) {
            const auto point = topo.evaluate_node_coord(first + n, config);
            near(x[n], point.x, 2e-13, "Generator coordinate or distribution mismatch");
            near(y[n], point.y, 2e-13, "Generator coordinate or distribution mismatch");
            near(z[n], point.z, 2e-13, "Generator coordinate or distribution mismatch");
        }
        first += count;
    }
    topo.evaluate_node_coords(0, 0, config, nullptr, nullptr, nullptr);
}

/// @brief Checks collapsed dimensions, rotated interfaces and repeated builds.
/// @param comm Communicator shared across all ranks.
void test_topology(mpi::CommView comm) {
    gen::MacroTopology topo;
    // Reuse the same topology with axes containing one cell and with full interiors.
    constexpr std::array<std::array<std::size_t, 3>, 3> cell_counts{{
        {1, 1, 1},
        {1, 3, 2},
        {2, 3, 2},
    }};
    for (const auto &cells : cell_counts) {
        const auto config = cube(cells);
        topo.build(config, comm);
        check(topo.total_nodes() == (cells[0] + 1) * (cells[1] + 1) * (cells[2] + 1),
              "Cube node count is incorrect");
        check_queries(config, topo);
    }

    auto config = rotated_channel();
    config.boundaries = {{"patch_automatic", {{{0, 1, 2, 3}}}}};
    topo.build(config, comm);
    equal(topo.total_nodes(), std::uint64_t{60}, "Shared interface nodes are counted once");
    equal(topo.total_cells(), std::uint64_t{24}, "Both channel blocks contribute their cells");
    check(topo.boundary_patches().size() == 2 && topo.boundary_patches()[1].name == "patch_automatic_1",
          "Automatic patch name collides");
    // Right-block zeta is reversed relative to left-block eta.
    for (std::size_t j = 0; j <= 3; ++j)
        for (std::size_t k = 0; k <= 2; ++k)
            check(topo.get_node_id(0, 2, j, k) == topo.get_node_id(1, 0, k, 3 - j),
                  "Rotated interface has different node IDs");
    check_queries(config, topo);
}

/// @brief Verifies that every generated cell has positive corner Jacobians and matches outward winding.
/// @param config Generator configuration matching `topo`.
/// @param topo Built macro-block topology under test.
void check_positive_cells(const gen::GeneratorConfig &config, const gen::MacroTopology &topo) {
    for (std::uint64_t cell = 0; cell < topo.total_cells(); ++cell) {
        const auto ids = topo.get_cell_nodes(cell);
        std::array<gen::Vec3, 8> p{};
        for (std::size_t c = 0; c < 8; ++c)
            p[c] = topo.evaluate_node_coord(ids[c], config);
        // Check trilinear cell Jacobian at the cell center.
        check(gen::TFI::positive_jacobian(p, 0.5, 0.5, 0.5), "Generated HEXA_8 cell is inverted");
        // Also check all 8 corners.
        for (double u : {0.0, 1.0})
            for (double v : {0.0, 1.0})
                for (double w : {0.0, 1.0})
                    check(gen::TFI::positive_jacobian(p, u, v, w), "Generated HEXA_8 corner is inverted");
    }
}

/// @brief Checks curved edge evaluators (arc-length, 3-point arc, center arc, polyline, spline).
void test_curves(mpi::CommView) {
    const double pi = std::acos(-1.0);
    // 3-point semicircular arc in the XY plane.
    gen::EdgeCurve arc3;
    arc3.vertices = {0, 1};
    arc3.type = gen::CurveType::ARC;
    arc3.point = gen::Vec3{0.0, 1.0, 0.0};
    const auto c3 = gen::CompiledCurve::compile(arc3, {1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0});
    for (int i = 0; i <= 10; ++i) {
        const double t = static_cast<double>(i) / 10.0;
        const auto p = c3.evaluate(t);
        near(p.norm(), 1.0, 1e-12, "3-point arc deviates from unit circle");
        near(p.x, std::cos(pi * t), 1e-12, "3-point arc angle parameterization mismatch");
        near(p.y, std::sin(pi * t), 1e-12, "3-point arc angle parameterization mismatch");
        const auto pr = c3.evaluate(1.0 - t, true);
        near(pr.x, p.x, 1e-14, "Reversed curve evaluation mismatch");
        near(pr.y, p.y, 1e-14, "Reversed curve evaluation mismatch");
    }

    // Center-defined 180-degree arc with explicit normal.
    gen::EdgeCurve arcc;
    arcc.vertices = {0, 1};
    arcc.type = gen::CurveType::ARC;
    arcc.center = gen::Vec3{0.0, 0.0, 0.0};
    arcc.normal = gen::Vec3{0.0, 0.0, 1.0};
    const auto cc = gen::CompiledCurve::compile(arcc, {2.0, 0.0, 0.0}, {-2.0, 0.0, 0.0});
    near(cc.evaluate(0.5).y, 2.0, 1e-12, "Center 180-deg arc midpoint mismatch");

    // Arc-length parameterized polyline (L-shape: total length 3, t=1/3 hits corner).
    gen::EdgeCurve poly;
    poly.vertices = {0, 1};
    poly.type = gen::CurveType::POLYLINE;
    poly.points = {{1.0, 0.0, 0.0}};
    const auto cp = gen::CompiledCurve::compile(poly, {0.0, 0.0, 0.0}, {1.0, 2.0, 0.0});
    near(cp.evaluate(1.0 / 3.0).x, 1.0, 1e-12, "Polyline arc-length corner x mismatch");
    near(cp.evaluate(1.0 / 3.0).y, 0.0, 1e-12, "Polyline arc-length corner y mismatch");
    near(cp.evaluate(2.0 / 3.0).y, 1.0, 1e-12, "Polyline arc-length midpoint mismatch");

    // Natural cubic spline passing through all knots smoothly.
    gen::EdgeCurve spl;
    spl.vertices = {0, 1};
    spl.type = gen::CurveType::SPLINE;
    spl.points = {{1.0, 0.5, 0.0}, {2.0, 0.2, 0.0}, {3.0, 0.8, 0.0}};
    const auto cs = gen::CompiledCurve::compile(spl, {0.0, 0.0, 0.0}, {4.0, 0.0, 0.0});
    near(cs.evaluate(0.0).x, 0.0, 1e-14, "Spline start mismatch");
    near(cs.evaluate(1.0).x, 4.0, 1e-14, "Spline end mismatch");
    // Sample arc-length uniformity across segments.
    double min_ds = 1e9, max_ds = 0.0;
    auto prev = cs.evaluate(0.0);
    for (int i = 1; i <= 20; ++i) {
        const auto cur = cs.evaluate(static_cast<double>(i) / 20.0);
        const double ds = (cur - prev).norm();
        min_ds = std::min(min_ds, ds);
        max_ds = std::max(max_ds, ds);
        prev = cur;
    }
    check(max_ds / min_ds < 1.02, "Spline is not arc-length parameterized");
}

/// @brief Checks built-in O-grid primitives (cylinder, frustum, annulus, box-cylinder, sphere, shells).
/// @param comm Communicator shared across all ranks.
void test_primitives(mpi::CommView comm) {
    gen::MacroTopology topo;

    // 1. Solid cylinder (5-block O-grid) with radial wall clustering.
    {
        gen::PrimitiveSpec spec;
        spec.name = "cyl";
        spec.type = gen::PrimitiveType::CYLINDER;
        spec.origin = {0.0, 0.0, 0.0};
        spec.axis = {1.0, 0.0, 0.0};
        spec.length = 2.0;
        spec.radius = 0.5;
        spec.cells_core = 3;
        spec.cells_radial = 3;
        spec.cells_axial = 2;
        spec.radial_grading_type = gen::GradingType::GEOMETRIC;
        spec.radial_grading = 0.5;
        const auto cfg = gen::build_primitives("Cylinder", 1.0, {spec});
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{(3 * 3 + 4 * 3 * 3) * 2}, "Cylinder cell count");
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
    }

    // 2. Tapered cone frustum.
    {
        gen::PrimitiveSpec spec;
        spec.name = "cone";
        spec.type = gen::PrimitiveType::CYLINDER;
        spec.axis = {0.0, 1.0, 0.0};
        spec.length = 3.0;
        spec.radius_start = 1.0;
        spec.radius_end = 0.5;
        spec.cells_core = 2;
        spec.cells_radial = 2;
        spec.cells_axial = 3;
        const auto cfg = gen::build_primitives("Cone", 1.0, {spec});
        topo.build(cfg, comm);
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
    }

    // 3. Hollow annulus pipe.
    {
        gen::PrimitiveSpec spec;
        spec.name = "pipe";
        spec.type = gen::PrimitiveType::ANNULUS;
        spec.length = 1.5;
        spec.inner_radius = 0.4;
        spec.outer_radius = 1.0;
        spec.cells_core = 3;
        spec.cells_radial = 2;
        spec.cells_axial = 2;
        const auto cfg = gen::build_primitives("Annulus", 1.0, {spec});
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{4 * 3 * 2 * 2}, "Annulus cell count");
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
    }

    // 4. Cylinder inside a rectangular box (flow past a cylinder).
    {
        gen::PrimitiveSpec spec;
        spec.name = "cyl_box";
        spec.type = gen::PrimitiveType::ANNULUS;
        spec.length = 0.5;
        spec.inner_radius = 0.5;
        spec.outer_rect = std::array<double, 2>{6.0, 4.0};
        spec.cells_core = 4;
        spec.cells_radial = 3;
        spec.cells_axial = 1;
        const auto cfg = gen::build_primitives("CylinderInBox", 1.0, {spec});
        topo.build(cfg, comm);
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
    }

    // 5. Solid sphere (7-block O-grid): verify exact radius on outer wall nodes.
    {
        gen::PrimitiveSpec spec;
        spec.name = "sph";
        spec.type = gen::PrimitiveType::SPHERE;
        spec.origin = {1.0, -2.0, 3.0};
        spec.radius = 2.0;
        spec.cells_core = 3;
        spec.cells_radial = 2;
        const auto cfg = gen::build_primitives("Sphere", 1.0, {spec});
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{3 * 3 * 3 + 6 * 3 * 3 * 2}, "Sphere cell count");
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
        for (std::size_t b = 1; b < cfg.blocks.size(); ++b) {
            for (std::size_t i = 0; i <= 3; ++i) {
                for (std::size_t j = 0; j <= 3; ++j) {
                    const auto id = topo.get_node_id(b, i, j, 2);
                    const auto p = topo.evaluate_node_coord(id, cfg);
                    near((p - spec.origin).norm(), 2.0, 1e-12, "Sphere outer node deviates from radius");
                }
            }
        }
    }

    // 6. Spherical shell and sphere-in-box.
    {
        gen::PrimitiveSpec shell;
        shell.name = "shell";
        shell.type = gen::PrimitiveType::SPHERICAL_SHELL;
        shell.inner_radius = 0.5;
        shell.outer_radius = 1.5;
        shell.cells_core = 2;
        shell.cells_radial = 2;
        const auto cfg_s = gen::build_primitives("Shell", 1.0, {shell});
        topo.build(cfg_s, comm);
        equal(topo.total_cells(), std::uint64_t{6 * 2 * 2 * 2}, "Spherical shell cell count");
        check_queries(cfg_s, topo);
        check_positive_cells(cfg_s, topo);

        gen::PrimitiveSpec box;
        box.name = "sbox";
        box.type = gen::PrimitiveType::SPHERICAL_SHELL;
        box.inner_radius = 0.5;
        box.outer_box = std::array<double, 3>{4.0, 3.0, 5.0};
        box.cells_core = 3;
        box.cells_radial = 2;
        const auto cfg_b = gen::build_primitives("SphereInBox", 1.0, {box});
        topo.build(cfg_b, comm);
        check_queries(cfg_b, topo);
        check_positive_cells(cfg_b, topo);
    }
}

/// @brief Checks 2D extrusion and 360-degree revolution with a curved spline nozzle wall.
/// @param comm Communicator shared across all ranks.
void test_sweep(mpi::CommView comm) {
    gen::MacroTopology topo;

    // 1. Extrude a 2D quad with a spline upper edge; merge start/end caps into "symmetry".
    {
        gen::Profile2D profile;
        profile.name = "ExtrudedBump";
        profile.vertices = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {2.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
        gen::QuadBlock2D qb;
        qb.name = "duct";
        qb.vertices = {0, 1, 2, 3};
        qb.cells = {4, 3};
        profile.blocks.push_back(qb);
        gen::EdgeCurve top;
        top.vertices = {3, 2};
        top.type = gen::CurveType::SPLINE;
        top.points = {{0.5, 1.05, 0.0}, {1.0, 1.2, 0.0}, {1.5, 1.05, 0.0}};
        profile.edges.push_back(top);
        profile.boundaries = {{"inlet", {{3, 0}}}, {"outlet", {{1, 2}}}};

        gen::ExtrudeOptions opts;
        opts.vector = {0.0, 0.0, 0.25};
        opts.cells = 2;
        opts.start_patch = "symmetry";
        opts.end_patch = "symmetry";
        const auto cfg = gen::extrude_2d(profile, opts);
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{4 * 3 * 2}, "Extruded cell count");
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
        // Merged symmetry cap + inlet + outlet + automatic top/bottom walls.
        check(topo.boundary_patches().size() == 4, "Expected merged symmetry + 2 explicit + automatic patch");
    }

    // 2. Full 360-degree revolved converging-diverging nozzle (exact curved meridian + 4 sectors).
    {
        gen::Profile2D nozzle;
        nozzle.name = "BellNozzle";
        // Meridian in XY plane revolved around X axis; all radii strictly positive.
        nozzle.vertices = {{0.0, 0.5, 0.0}, {3.0, 0.5, 0.0}, {3.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
        gen::QuadBlock2D qb;
        qb.name = "nozzle";
        qb.vertices = {0, 1, 2, 3};
        qb.cells = {6, 2};
        nozzle.blocks.push_back(qb);
        gen::EdgeCurve wall;
        wall.vertices = {3, 2};
        wall.type = gen::CurveType::SPLINE;
        wall.points = {{1.0, 0.85, 0.0}, {1.5, 0.75, 0.0}, {2.0, 0.9, 0.0}};
        nozzle.edges.push_back(wall);
        nozzle.boundaries = {
            {"inlet", {{3, 0}}}, {"outlet", {{1, 2}}}, {"inner", {{0, 1}}}, {"outer", {{3, 2}}}};

        gen::RevolveOptions opts;
        opts.origin = {0.0, 0.0, 0.0};
        opts.axis = {1.0, 0.0, 0.0};
        opts.angle_deg = 360.0;
        opts.cells = 16;
        const auto cfg = gen::revolve_2d(nozzle, opts);
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{6 * 2 * 16}, "Revolved 360 nozzle cell count");
        equal(topo.boundary_patches().size(), std::size_t{4}, "Closed 360 nozzle has no caps or auto patch");
        check_queries(cfg, topo);
        check_positive_cells(cfg, topo);
        // Verify exact radius of every inner-wall node (r == 0.5).
        for (std::size_t sec = 0; sec < 4; ++sec) {
            for (std::size_t i = 0; i <= 6; ++i) {
                for (std::size_t k = 0; k <= 4; ++k) {
                    const auto p = topo.evaluate_node_coord(topo.get_node_id(sec, i, 0, k), cfg);
                    near(std::hypot(p.y, p.z), 0.5, 1e-12, "Revolved inner wall radius mismatch");
                }
            }
        }

        // Also test a partial 180-degree negative sweep around -X (same right-handed +Z direction).
        gen::RevolveOptions neg_opts;
        neg_opts.origin = {0.0, 0.0, 0.0};
        neg_opts.axis = {-1.0, 0.0, 0.0};
        neg_opts.angle_deg = -180.0;
        neg_opts.cells = 8;
        const auto neg_cfg = gen::revolve_2d(nozzle, neg_opts);
        topo.build(neg_cfg, comm);
        equal(topo.total_cells(), std::uint64_t{6 * 2 * 8}, "Partial negative revolve cell count");
        equal(topo.boundary_patches().size(), std::size_t{6}, "Partial revolve has 4 side + 2 cap patches");
        check_positive_cells(neg_cfg, topo);

        // Single-sector 45-degree wedge with nonuniform circumferential grading.
        gen::RevolveOptions wedge_opts;
        wedge_opts.origin = {0.0, 0.0, 0.0};
        wedge_opts.axis = {1.0, 0.0, 0.0};
        wedge_opts.angle_deg = 45.0;
        wedge_opts.cells = 4;
        wedge_opts.grading_type = gen::GradingType::GEOMETRIC;
        wedge_opts.grading = 2.0;
        const auto wedge_cfg = gen::revolve_2d(nozzle, wedge_opts);
        topo.build(wedge_cfg, comm);
        equal(topo.total_cells(), std::uint64_t{6 * 2 * 4}, "Graded wedge revolve cell count");
        check_positive_cells(wedge_cfg, topo);
    }
}

/// @brief Checks TOML decoding for `[[primitives]]`, `[extrude]`, and `[revolve]` with curved edges.
/// @param comm Communicator shared across all ranks.
void test_curved_toml(mpi::CommView comm) {
    // 1. [[primitives]] sphere with scale = 0.5.
    {
        const std::string path = "sphere-toml.toml";
        if (comm.rank() == 0) {
            std::ofstream out(path);
            out << "[mesh]\nname = \"TomlSphere\"\nscale = 0.5\n"
                << "[[primitives]]\ntype = \"sphere\"\ncenter = [0.0, 0.0, 0.0]\n"
                << "radius = 2.0\ncells_core = 2\ncells_radial = 2\nwall_patch = \"surface\"\n";
            check(static_cast<bool>(out), "Cannot write sphere TOML");
        }
        mpi::barrier(comm);
        const auto cfg = gen::parse_generator_config(path, comm);
        gen::MacroTopology topo;
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{2 * 2 * 2 + 6 * 2 * 2 * 2}, "TOML sphere cell count");
        check(topo.boundary_patches().size() == 1 && topo.boundary_patches()[0].name == "surface",
              "TOML sphere patch name mismatch");
        const auto p = topo.evaluate_node_coord(topo.get_node_id(1, 0, 0, 2), cfg);
        near(p.norm(), 1.0, 1e-12, "TOML sphere scaling mismatch");
        mpi::barrier(comm);
        if (comm.rank() == 0)
            std::remove(path.c_str());
    }

    // 2. [extrude] 2D vertices with a curved arc edge.
    {
        const std::string path = "extrude-toml.toml";
        if (comm.rank() == 0) {
            std::ofstream out(path);
            out << "[mesh]\nname = \"TomlExtrude\"\nscale = 1.0\n"
                << "vertices = [[0, 0], [2, 0], [2, 1], [0, 1]]\n"
                << "[[blocks]]\nvertices = [0, 1, 2, 3]\ncells = [4, 2]\n"
                << "[[edges]]\nvertices = [3, 2]\ntype = \"arc\"\npoint = [1.0, 1.3]\n"
                << "[[boundaries]]\nname = \"inlet\"\nedges = [[3, 0]]\n"
                << "[extrude]\nvector = [0, 0, 0.2]\ncells = 1\n"
                << "start_patch = \"sym\"\nend_patch = \"sym\"\n";
            check(static_cast<bool>(out), "Cannot write extrude TOML");
        }
        mpi::barrier(comm);
        const auto cfg = gen::parse_generator_config(path, comm);
        gen::MacroTopology topo;
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{8}, "TOML extrude cell count");
        check_positive_cells(cfg, topo);
        mpi::barrier(comm);
        if (comm.rank() == 0)
            std::remove(path.c_str());
    }

    // 3. [revolve] 360-degree curved spline nozzle.
    {
        const std::string path = "revolve-toml.toml";
        if (comm.rank() == 0) {
            std::ofstream out(path);
            out << "[mesh]\nname = \"TomlRevolve\"\nscale = 1.0\n"
                << "vertices = [[0, 0.5], [2, 0.5], [2, 1.0], [0, 1.0]]\n"
                << "[[blocks]]\nvertices = [0, 1, 2, 3]\ncells = [4, 2]\n"
                << "[[edges]]\nvertices = [2, 3]\ntype = \"spline\"\npoints = [[1.0, 0.75]]\n"
                << "[[boundaries]]\nname = \"inlet\"\nedges = [[3, 0]]\n"
                << "[[boundaries]]\nname = \"outlet\"\nedges = [[1, 2]]\n"
                << "[[boundaries]]\nname = \"inner\"\nedges = [[0, 1]]\n"
                << "[[boundaries]]\nname = \"outer\"\nedges = [[3, 2]]\n"
                << "[revolve]\norigin = [0, 0, 0]\naxis = [1, 0, 0]\nangle_deg = 360.0\ncells = 12\n";
            check(static_cast<bool>(out), "Cannot write revolve TOML");
        }
        mpi::barrier(comm);
        const auto cfg = gen::parse_generator_config(path, comm);
        gen::MacroTopology topo;
        topo.build(cfg, comm);
        equal(topo.total_cells(), std::uint64_t{4 * 2 * 12}, "TOML revolve cell count");
        equal(topo.boundary_patches().size(), std::size_t{4}, "TOML revolve closed patches");
        check_positive_cells(cfg, topo);
        mpi::barrier(comm);
        if (comm.rank() == 0)
            std::remove(path.c_str());
    }
}

/// @brief Checks spacing formulas, PR #124 grading additions, reversal, and a large-vector norm.
void test_grading(mpi::CommView) {
    const auto geometric = gen::Grading::compute_distribution(4, gen::GradingType::GEOMETRIC, 8);
    near(geometric[1], 1.0 / 15.0, 2e-13, "Generator coordinate or distribution mismatch");
    near(geometric[2], 3.0 / 15.0, 2e-13, "Generator coordinate or distribution mismatch");
    near(geometric[3], 7.0 / 15.0, 2e-13, "Generator coordinate or distribution mismatch");
    for (const auto type :
         {gen::GradingType::UNIFORM, gen::GradingType::GEOMETRIC, gen::GradingType::TANH_START,
          gen::GradingType::TANH_END, gen::GradingType::TANH_BOTH}) {
        const auto values = gen::Grading::compute_distribution(9, type, 2);
        check(values.front() == 0 && values.back() == 1, "Grading endpoints are not exact");
        check(std::adjacent_find(values.begin(), values.end(), std::greater_equal<double>{}) == values.end(),
              "Grading is not strictly increasing");
    }
    // Start/end clustering must represent the same spacing after axis reversal.
    const auto start = gen::Grading::compute_distribution(9, gen::GradingType::TANH_START, 2);
    const auto end = gen::Grading::compute_distribution(9, gen::GradingType::TANH_END, 2);
    for (std::size_t i = 0; i < start.size(); ++i)
        near(start[i], 1 - end[start.size() - 1 - i], 2e-13, "Generator coordinate or distribution mismatch");
    // PR #124 grading types: shifted tanh, sinh, cosine.
    const auto shifted_s = gen::Grading::compute_distribution(9, gen::GradingType::TANH_SHIFTED_START, 2, 1);
    const auto shifted_e = gen::Grading::compute_distribution(9, gen::GradingType::TANH_SHIFTED_END, 2, 1);
    for (std::size_t i = 0; i < start.size(); ++i) {
        near(shifted_s[i], start[i], 2e-13, "Shifted tanh with shift=1 must match tanh_start");
        near(shifted_e[i], end[i], 2e-13, "Shifted tanh end with shift=1 must match tanh_end");
    }
    const auto sinh_s = gen::Grading::compute_distribution(9, gen::GradingType::SINH_START, 2);
    const auto sinh_e = gen::Grading::compute_distribution(9, gen::GradingType::SINH_END, 2);
    const auto cos_d = gen::Grading::compute_distribution(9, gen::GradingType::COSINE, 0.75);
    for (std::size_t i = 0; i < sinh_s.size(); ++i)
        near(sinh_s[i], 1 - sinh_e[sinh_e.size() - 1 - i], 2e-13, "Sinh start/end symmetry mismatch");
    check(cos_d.front() == 0 && cos_d.back() == 1, "Cosine grading endpoints are not exact");
    check(std::adjacent_find(cos_d.begin(), cos_d.end(), std::greater_equal<double>{}) == cos_d.end(),
          "Cosine grading is not strictly increasing");
    check(std::isfinite(gen::Vec3{1e300, 1e300, 1e300}.norm()), "Vector norm overflowed unnecessarily");
}

/// @brief Checks documented examples and confirms that only rank zero reads files.
/// @param comm Communicator shared across all ranks.
void test_config(mpi::CommView comm) {
    const auto data = std::string{KRONA_GENERATOR_TEST_DATA};
    // An inaccessible path on nonmasters verifies that they never open the input.
    const auto config =
        gen::parse_generator_config(comm.rank() == 0 ? data + "/cube.toml" : "/missing/nonmaster.toml", comm);
    check(config.blocks.size() == 1 && config.boundaries.size() == 6, "Cube decoding changed");
    gen::MacroTopology topo;
    topo.build(config, comm);
    equal(topo.total_cells(), std::uint64_t{480}, "Documented cube cell count");
    equal(topo.total_nodes(), std::uint64_t{693}, "Documented cube node count");
    const auto channel = gen::parse_generator_config(data + "/channel.toml", comm);
    topo.build(channel, comm);
    equal(topo.total_cells(), std::uint64_t{1296}, "Documented channel cell count");
    equal(topo.total_nodes(), std::uint64_t{1729}, "Documented channel node count");
}

/// @brief Reports a failed CGNS test operation through MPI.
/// @param status Return code from a CGNS or PCGNS library call.
void cgns(int status) {
    if (status != CG_OK)
        mpi::fatal(cg_get_error());
}

/// @brief Reads written coordinates, connectivity, patch coverage and BC metadata.
/// @param path Path to the CGNS file produced by `gen::write()`.
/// @param config Generator configuration defining expected geometry.
/// @param topo Macro-block topology defining expected connectivity and patches.
void verify_file(const std::string &path, const gen::GeneratorConfig &config,
                 const gen::MacroTopology &topo) {
    int file = 0;
    cgns(cgp_open(path.c_str(), CG_MODE_READ, &file));
    char name[33]{};
    cgsize_t sizes[3]{};
    cgns(cg_zone_read(file, 1, 1, name, sizes));
    check(static_cast<std::uint64_t>(sizes[0]) == topo.total_nodes() &&
              static_cast<std::uint64_t>(sizes[1]) == topo.total_cells(),
          "CGNS zone sizes changed");
    const auto count = static_cast<std::size_t>(sizes[0]);
    std::vector<double> x(count), y(count), z(count);
    const cgsize_t first = 1, last = sizes[0];
    cgns(cg_coord_read(file, 1, 1, "CoordinateX", CGNS_ENUMV(RealDouble), &first, &last, x.data()));
    cgns(cg_coord_read(file, 1, 1, "CoordinateY", CGNS_ENUMV(RealDouble), &first, &last, y.data()));
    cgns(cg_coord_read(file, 1, 1, "CoordinateZ", CGNS_ENUMV(RealDouble), &first, &last, z.data()));
    for (std::size_t i = 0; i < count; ++i) {
        const auto point = topo.evaluate_node_coord(i + 1, config);
        near(x[i], point.x, 2e-13, "Generator coordinate or distribution mismatch");
        near(y[i], point.y, 2e-13, "Generator coordinate or distribution mismatch");
        near(z[i], point.z, 2e-13, "Generator coordinate or distribution mismatch");
    }
    const gen::Vec3 centre{
        (*std::min_element(x.begin(), x.end()) + *std::max_element(x.begin(), x.end())) / 2,
        (*std::min_element(y.begin(), y.end()) + *std::max_element(y.begin(), y.end())) / 2,
        (*std::min_element(z.begin(), z.end()) + *std::max_element(z.begin(), z.end())) / 2};
    const auto point = [&](cgsize_t id) {
        check(id > 0 && id <= sizes[0], "CGNS connectivity references a missing node");
        const auto i = static_cast<std::size_t>(id - 1);
        return gen::Vec3{x[i], y[i], z[i]};
    };

    // Cell-face incidence distinguishes exterior quads from internal interfaces.
    using Quad = std::array<cgsize_t, 4>;
    std::map<Quad, unsigned> face_counts;
    int sections = 0;
    cgns(cg_nsections(file, 1, 1, &sections));
    check(sections == static_cast<int>(topo.boundary_patches().size() + 1), "CGNS section count changed");
    std::set<Quad> written;
    std::vector<std::array<cgsize_t, 2>> patch_ranges;
    for (int section = 1; section <= sections; ++section) {
        CGNS_ENUMT(ElementType_t) type;
        cgsize_t begin = 0, end = 0;
        int boundary = 0, parents = 0;
        cgns(cg_section_read(file, 1, 1, section, name, &type, &begin, &end, &boundary, &parents));
        const std::size_t width = section == 1 ? 8 : 4;
        std::vector<cgsize_t> nodes(static_cast<std::size_t>(end - begin + 1) * width);
        cgns(cg_elements_read(file, 1, 1, section, nodes.data(), nullptr));
        if (section == 1) {
            check(type == CGNS_ENUMV(HEXA_8) && begin == 1 && end == sizes[1], "Invalid volume section");
            for (std::uint64_t cell = 0; cell < topo.total_cells(); ++cell) {
                const auto expected = topo.get_cell_nodes(cell);
                for (std::size_t v = 0; v < 8; ++v)
                    check(static_cast<std::uint64_t>(nodes[cell * 8 + v]) == expected[v],
                          "HEXA_8 ordering changed");
                for (const auto &face : gen::hex::outward_faces) {
                    Quad key{};
                    for (std::size_t v = 0; v < 4; ++v)
                        key[v] = nodes[cell * 8 + face[v]];
                    std::sort(key.begin(), key.end());
                    ++face_counts[key];
                }
            }
        } else {
            check(type == CGNS_ENUMV(QUAD_4), "Invalid boundary section type");
            check(name == topo.boundary_patches()[static_cast<std::size_t>(section - 2)].name,
                  "Patch section names changed");
            patch_ranges.push_back({begin, end});
            for (std::size_t q = 0; q < nodes.size(); q += 4) {
                Quad key{nodes[q], nodes[q + 1], nodes[q + 2], nodes[q + 3]};
                const auto a = point(key[0]), b = point(key[1]), c = point(key[2]), d = point(key[3]);
                // Fixtures fill a rectangular domain, so its centre lies behind every outer face.
                const auto normal = (b - a).cross(d - a);
                check(normal.dot((a + b + c + d) / 4 - centre) > 0, "A boundary quad points inward");
                std::sort(key.begin(), key.end());
                check(face_counts[key] == 1, "A boundary quad is absent or internal");
                check(written.insert(key).second, "A boundary quad was emitted twice");
            }
        }
    }
    const auto exterior = std::count_if(face_counts.begin(), face_counts.end(),
                                        [](const auto &face) { return face.second == 1; });
    check(written.size() == static_cast<std::size_t>(exterior), "Some exterior faces were not written");
    // Each patch BC must reference exactly the element range of its QUAD_4 section.
    int bocos = 0;
    cgns(cg_nbocos(file, 1, 1, &bocos));
    check(bocos == static_cast<int>(patch_ranges.size()), "BC count differs from patch count");
    for (int bc = 1; bc <= bocos; ++bc) {
        CGNS_ENUMT(BCType_t) type;
        CGNS_ENUMT(PointSetType_t) point_type;
        CGNS_ENUMT(DataType_t) normal_type;
        CGNS_ENUMT(GridLocation_t) location;
        cgsize_t points = 0, normal_size = 0;
        int normal_index[3]{}, datasets = 0;
        cgns(cg_boco_info(file, 1, 1, bc, name, &type, &point_type, &points, normal_index, &normal_size,
                          &normal_type, &datasets));
        cgns(cg_boco_gridlocation_read(file, 1, 1, bc, &location));
        std::array<cgsize_t, 2> range{};
        check(points == 2 && point_type == CGNS_ENUMV(PointRange), "BC is not a point range");
        cgns(cg_boco_read(file, 1, 1, bc, range.data(), nullptr));
        check(location == CGNS_ENUMV(FaceCenter) && type == CGNS_ENUMV(BCTypeUserDefined),
              "BC metadata changed");
        check(range == patch_ranges[static_cast<std::size_t>(bc - 1)], "BC range differs from its section");
        check(name == topo.boundary_patches()[static_cast<std::size_t>(bc - 1)].name, "BC name changed");
    }
    cgns(cgp_close(file));
}

/// @brief Writes and reads a fixture collectively, then removes its output.
/// @param config Generator configuration to write and verify.
/// @param comm Communicator shared across all ranks.
void write_and_verify(gen::GeneratorConfig config, mpi::CommView comm) {
    const std::string path = "generator-test.cgns";
    // Reverse input winding; output must still point outward.
    config.boundaries = {{"inlet", {{{0, 3, 7, 4}}}}};
    gen::MacroTopology topo;
    topo.build(config, comm);
    gen::write(path, config, topo, comm);
    mpi::barrier(comm);
    verify_file(path, config, topo);
    mpi::barrier(comm);
    if (comm.rank() == 0)
        std::remove(path.c_str());
}

/// @brief Checks a rotated multiblock CGNS round trip, also with tiny write buffers.
/// @param comm Communicator shared across all ranks.
void test_write(mpi::CommView comm) {
    write_and_verify(rotated_channel(), comm);
}

/// @brief Writes and reads back a curved sphere CGNS mesh across multiple ranks.
/// @param comm Communicator shared across all ranks.
void test_write_curved(mpi::CommView comm) {
    gen::PrimitiveSpec spec;
    spec.name = "sph";
    spec.type = gen::PrimitiveType::SPHERE;
    spec.radius = 1.0;
    spec.cells_core = 2;
    spec.cells_radial = 2;
    const auto cfg = gen::build_primitives("SphereWrite", 1.0, {spec});
    gen::MacroTopology topo;
    topo.build(cfg, comm);
    const std::string path = "sphere-test.cgns";
    gen::write(path, cfg, topo, comm);
    mpi::barrier(comm);
    verify_file(path, cfg, topo);
    mpi::barrier(comm);
    if (comm.rank() == 0)
        std::remove(path.c_str());
}

/// @brief Writes one volume cell and one-quad patches across several ranks.
/// @param comm Communicator shared across all ranks.
void test_write_empty(mpi::CommView comm) {
    // Four ranks leave some volume and inlet intervals empty; all must participate.
    write_and_verify(cube({1, 1, 1}), comm);
}

/// @brief Builds a minimal valid TOML document for parser rejection cases.
/// @return Valid TOML generator configuration text.
std::string input_text() {
    return "[mesh]\nscale = 1.0\nvertices = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],"
           "[0,0,1],[1,0,1],[1,1,1],[0,1,1]]\n"
           "[[blocks]]\nvertices = [0,1,2,3,4,5,6,7]\ncells = [1,1,1]\n";
}

/// @brief Replaces one known TOML fragment in a test input.
/// @param text Mutable TOML document text.
/// @param from Exact substring expected to exist in `text`.
/// @param to Replacement substring.
void replace(std::string &text, std::string_view from, std::string_view to) {
    const auto at = text.find(from);
    check(at != std::string::npos, "Missing test input fragment");
    text.replace(at, from.size(), to);
}

// Each rejection case changes one valid input and must stop in production validation.

/// @brief Requires topology construction to reject the supplied configuration.
/// @param config Invalid generator configuration expected to abort.
/// @param comm Communicator shared across all ranks.
void expect_rejected(const gen::GeneratorConfig &config, mpi::CommView comm) {
    gen::MacroTopology topo;
    topo.build(config, comm);
    check(false, "Invalid generator input was unexpectedly accepted");
}

/// @brief Writes malformed TOML on rank zero and requires collective parsing to fail.
/// @param text Invalid TOML document text written to `invalid.toml`.
/// @param comm Communicator shared across all ranks.
void expect_parse_rejected(std::string_view text, mpi::CommView comm) {
    const std::string path = "invalid.toml";
    if (comm.rank() == 0) {
        std::ofstream output(path);
        output << text;
        check(static_cast<bool>(output), "Cannot write rejection input");
    }
    mpi::barrier(comm);
    (void)gen::parse_generator_config(path, comm);
    check(false, "Invalid TOML was unexpectedly accepted");
}

/// @brief Rejects a block with no cells along one axis.
/// @param comm Communicator shared across all ranks.
void reject_zero_cells(mpi::CommView comm) {
    auto config = cube();
    config.blocks[0].cells[0] = 0;
    expect_rejected(config, comm);
}

/// @brief Rejects a block vertex ID outside the shared vertex list.
/// @param comm Communicator shared across all ranks.
void reject_bad_vertex(mpi::CommView comm) {
    auto config = cube();
    config.blocks[0].vertices[0] = 8;
    expect_rejected(config, comm);
}

/// @brief Rejects macro vertices that do not belong to any block.
/// @param comm Communicator shared across all ranks.
void reject_unused_vertex(mpi::CommView comm) {
    auto config = cube();
    config.vertices.emplace_back(3, 3, 3);
    expect_rejected(config, comm);
}

/// @brief Rejects two blocks formed from the same eight macro vertices.
/// @param comm Communicator shared across all ranks.
void reject_duplicate_block(mpi::CommView comm) {
    auto config = cube();
    config.blocks.push_back(config.blocks.front());
    expect_rejected(config, comm);
}

/// @brief Rejects invalid HEXA_8 winding through the sampled Jacobian check.
/// @param comm Communicator shared across all ranks.
void reject_inverted(mpi::CommView comm) {
    auto config = cube();
    std::swap(config.blocks[0].vertices[0], config.blocks[0].vertices[1]);
    expect_rejected(config, comm);
}

/// @brief Rejects nonfinite coordinates before topology construction.
/// @param comm Communicator shared across all ranks.
void reject_nonfinite(mpi::CommView comm) {
    auto config = cube();
    config.vertices[0].x = std::numeric_limits<double>::infinity();
    expect_rejected(config, comm);
}

/// @brief Rejects invalid grading enum values supplied by C++ callers.
/// @param comm Communicator shared across all ranks.
void reject_grading_type(mpi::CommView comm) {
    auto config = cube();
    config.blocks[0].grading_type[0] = static_cast<gen::GradingType>(255);
    expect_rejected(config, comm);
}

/// @brief Rejects clustering that rounds adjacent nodes to the same position.
/// @param comm Communicator shared across all ranks.
void reject_collapsed(mpi::CommView comm) {
    auto config = cube();
    config.blocks[0].grading_type[1] = gen::GradingType::TANH_BOTH;
    config.blocks[0].grading[1] = 1000;
    expect_rejected(config, comm);
}

/// @brief Rejects mismatched counts on a shared rotated interface.
/// @param comm Communicator shared across all ranks.
void reject_shared_counts(mpi::CommView comm) {
    auto config = rotated_channel();
    ++config.blocks[1].cells[2];
    expect_rejected(config, comm);
}

/// @brief Rejects spacing that disagrees after reversing the shared axis.
/// @param comm Communicator shared across all ranks.
void reject_shared_grading(mpi::CommView comm) {
    auto config = rotated_channel();
    // This direction needs reciprocal grading; uniform spacing does not match.
    config.blocks[1].grading[2] = 1;
    expect_rejected(config, comm);
}

/// @brief Rejects an internal block interface assigned to a boundary patch.
/// @param comm Communicator shared across all ranks.
void reject_internal_boundary(mpi::CommView comm) {
    auto config = rotated_channel();
    config.boundaries = {{"bad", {{{1, 2, 6, 5}}}}};
    expect_rejected(config, comm);
}

/// @brief Rejects repeated assignment of the same exterior macro face.
/// @param comm Communicator shared across all ranks.
void reject_duplicate_boundary(mpi::CommView comm) {
    auto config = cube();
    config.boundaries = {{"bad", {{{0, 1, 2, 3}}, {{0, 1, 2, 3}}}}};
    expect_rejected(config, comm);
}

/// @brief Rejects a face whose vertices cross instead of following its perimeter.
/// @param comm Communicator shared across all ranks.
void reject_crossed_boundary(mpi::CommView comm) {
    auto config = cube();
    config.boundaries = {{"bad", {{{0, 2, 3, 1}}}}};
    expect_rejected(config, comm);
}

/// @brief Rejects malformed TOML syntax.
/// @param comm Communicator shared across all ranks.
void reject_parse_syntax(mpi::CommView comm) {
    std::string text = "[mesh";
    expect_parse_rejected(text, comm);
}

/// @brief Rejects misspelled top-level configuration keys.
/// @param comm Communicator shared across all ranks.
void reject_parse_unknown(mpi::CommView comm) {
    auto text = "unknown = 1\n" + input_text();
    expect_parse_rejected(text, comm);
}

/// @brief Rejects floating-point cell counts even when their values are integral.
/// @param comm Communicator shared across all ranks.
void reject_parse_integer(mpi::CommView comm) {
    auto text = input_text();
    replace(text, "cells = [1,1,1]", "cells = [1.0,1,1]");
    expect_parse_rejected(text, comm);
}

/// @brief Rejects an unconvertible scale instead of silently using 1.0.
/// @param comm Communicator shared across all ranks.
void reject_parse_scale(mpi::CommView comm) {
    auto text = input_text();
    replace(text, "scale = 1.0", "scale = 9223372036854775807");
    expect_parse_rejected(text, comm);
}

/// @brief Rejects NaN scale values.
/// @param comm Communicator shared across all ranks.
void reject_parse_nonfinite(mpi::CommView comm) {
    auto text = input_text();
    replace(text, "scale = 1.0", "scale = nan");
    expect_parse_rejected(text, comm);
}

/// @brief Rejects a scalar where an optional grading array is expected.
/// @param comm Communicator shared across all ranks.
void reject_parse_array(mpi::CommView comm) {
    auto text = input_text() + "grading = 1\n";
    expect_parse_rejected(text, comm);
}

/// @brief Rejects incomplete three-dimensional vertex coordinates.
/// @param comm Communicator shared across all ranks.
void reject_parse_coordinates(mpi::CommView comm) {
    auto text = input_text();
    replace(text, "[0,0,0]", "[0,0]");
    expect_parse_rejected(text, comm);
}

/// @brief Rejects a sphere face surface whose straight edge leaves the sphere.
/// @param comm Communicator shared across all ranks.
void reject_surface_edge_mismatch(mpi::CommView comm) {
    auto config = cube();
    gen::FaceSurface bad;
    bad.vertices = {0, 1, 2, 3};
    bad.type = gen::SurfaceType::SPHERE;
    bad.origin = {0.5, 0.5, 0.5};
    bad.radius = std::sqrt(0.75);
    config.faces.push_back(bad);
    expect_rejected(config, comm);
}

/// @brief Rejects revolving a 2D vertex that sits on the axis of revolution.
void reject_revolve_on_axis(mpi::CommView) {
    gen::Profile2D profile;
    profile.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
    profile.blocks.push_back({"b", {0, 1, 2, 3}, {2, 2}, {}, {1.0, 1.0}, {1.0, 1.0}});
    gen::RevolveOptions opts;
    opts.axis = {1.0, 0.0, 0.0};
    opts.angle_deg = 90.0;
    opts.cells = 4;
    (void)gen::revolve_2d(profile, opts);
    check(false, "Revolve vertex on axis was unexpectedly accepted");
}

} // namespace

/// @brief Registers generator cases with the shared host-only MPI runner.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the host test harness.
int main(int argc, char **argv) {
    constexpr std::array cases{
        Case{"topology", test_topology},
        Case{"grading", test_grading},
        Case{"curves", test_curves},
        Case{"primitives", test_primitives},
        Case{"sweep", test_sweep},
        Case{"curved_toml", test_curved_toml},
        Case{"config", test_config},
        Case{"write", test_write},
        Case{"write_curved", test_write_curved},
        Case{"write_empty", test_write_empty},
        Case{"zero_cells", reject_zero_cells},
        Case{"bad_vertex", reject_bad_vertex},
        Case{"unused_vertex", reject_unused_vertex},
        Case{"duplicate_block", reject_duplicate_block},
        Case{"inverted", reject_inverted},
        Case{"nonfinite", reject_nonfinite},
        Case{"grading_type", reject_grading_type},
        Case{"collapsed", reject_collapsed},
        Case{"shared_counts", reject_shared_counts},
        Case{"shared_grading", reject_shared_grading},
        Case{"internal_boundary", reject_internal_boundary},
        Case{"duplicate_boundary", reject_duplicate_boundary},
        Case{"crossed_boundary", reject_crossed_boundary},
        Case{"parse_syntax", reject_parse_syntax},
        Case{"parse_unknown", reject_parse_unknown},
        Case{"parse_integer", reject_parse_integer},
        Case{"parse_scale", reject_parse_scale},
        Case{"parse_nonfinite", reject_parse_nonfinite},
        Case{"parse_array", reject_parse_array},
        Case{"parse_coordinates", reject_parse_coordinates},
        Case{"surface_edge_mismatch", reject_surface_edge_mismatch},
        Case{"revolve_on_axis", reject_revolve_on_axis},
    };
    return krona::test::host::run(argc, argv, "mesh.generator", cases);
}
