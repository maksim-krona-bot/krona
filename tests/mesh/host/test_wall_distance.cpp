#include "fixtures.hpp"

#include <harness/host_runner.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/aux_geometry.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {

namespace host = krona::mesh::host;
namespace fixture = krona::test::mesh_host;
namespace mpi = krona::mpi;
using krona::GeometryReal;
using krona::LocalIndex;
using krona::test::host::Case;
using krona::test::host::check;
using krona::test::host::near;
using Point = std::array<GeometryReal, 3>;
constexpr host::WallDistanceOptions geometric{.method = host::WallDistanceMethod::Geometric};

/// @brief Checks a geometric distance against a reference in mesh units.
/// @param actual Returned distance.
/// @param expected Analytic or exhaustive reference.
void compare(GeometryReal actual, double expected) {
    const auto tolerance = 64 * std::numeric_limits<GeometryReal>::epsilon() * std::max(1.0, expected);
    near(static_cast<double>(actual), expected, tolerance, "Incorrect nearest wall distance");
}

/// @brief Verifies a remote plane, halo updates, graph reuse and ranks without owned cells.
/// @param comm Partition communicator.
void planes(mpi::CommView comm) {
    for (const auto order : {host::ReorderMethod::NONE, host::ReorderMethod::RCM}) {
        for (const auto length : {3, 23}) {
            auto mesh = fixture::migrate(fixture::chain(comm, length), comm);
            // The perpendicular foot on x = 0.75 y stays inside the left face for all cells.
            for (std::size_t i = 0; i < mesh.node_y.size(); ++i) {
                mesh.node_y[i] *= 32;
                mesh.node_x[i] += GeometryReal{0.75} * mesh.node_y[i];
            }
            (void)host::compute_mesh_geometry(mesh, comm);
            host::reorder_local_mesh(mesh, order);
            host::MeshAuxConnectivity connectivity;
            host::MeshAuxGeometry geometry;
            const std::array<std::uint8_t, 2> left{1, 0}, none{};
            const auto result = geometry.add_wall_distance(mesh, connectivity, comm, left, geometric);
            check(result.converged && result.unreachable_owned == 0 && result.sweeps == 0 &&
                  result.relative_change == 0 && geometry.has_wall_dist(), "Geometric completion");
            check(connectivity.active_mask == krona::mesh::AuxConnType::None, "Unexpected graph construction");
            for (std::size_t i = 0; i < mesh.cell_gid.size(); ++i)
                compare(geometry.cell_wall_dist[i], (static_cast<double>(mesh.cell_gid[i]) + 0.5) / 1.25);

            const auto missing = geometry.add_wall_distance(mesh, connectivity, comm, none, geometric);
            check(missing.converged && missing.unreachable_owned == mesh.n_cells_g, "No wall on any rank");
            for (const auto d : geometry.cell_wall_dist) check(std::isinf(d) && d > 0, "Expected positive infinity");

            const auto graph = geometry.add_wall_distance(mesh, connectivity, comm, left);
            check(graph.converged && graph.sweeps > 0, "Graph remains the default after geometric queries");
            for (std::size_t i = 0; i < mesh.cell_gid.size(); ++i)
                compare(geometry.cell_wall_dist[i], static_cast<double>(mesh.cell_gid[i]) + 0.5);
        }
    }
    auto empty = fixture::migrate(fixture::distribute(comm, {}, {}, {}), comm);
    (void)host::compute_mesh_geometry(empty, comm);
    host::reorder_local_mesh(empty);
    host::MeshAuxGeometry geometry;
    host::MeshAuxConnectivity connectivity;
    const auto result = geometry.add_wall_distance(empty, connectivity, comm, {}, geometric);
    check(result.converged && result.unreachable_owned == 0 && geometry.cell_wall_dist.empty(), "Empty mesh");
}

/// @brief Includes unlabelled faces only when the caller marks them as walls.
/// @param comm Partition communicator.
void unlabelled(mpi::CommView comm) {
    auto mesh = fixture::migrate(fixture::chain(comm, 7), comm);
    (void)host::compute_mesh_geometry(mesh, comm);
    host::reorder_local_mesh(mesh, host::ReorderMethod::RCM);
    for (auto& patch : mesh.face_patch)
        if (patch == 0) patch = krona::mesh::invalid_patch_id;
    const std::array<std::uint8_t, 2> none{};
    host::MeshAuxConnectivity connectivity;
    host::MeshAuxGeometry geometry;
    for (const auto method : {host::WallDistanceMethod::Graph, host::WallDistanceMethod::Geometric}) {
        const auto missing = geometry.add_wall_distance(mesh, connectivity, comm, none, {.method = method});
        check(missing.unreachable_owned == mesh.n_cells_g, "Unlabelled faces are ignored by default");
        const auto found = geometry.add_wall_distance(mesh, connectivity, comm, none,
                                                      {.method = method, .include_unlabelled = true});
        check(found.converged && !found.unreachable_owned, "Unlabelled wall was missed");
        for (std::size_t i = 0; i < mesh.cell_gid.size(); ++i)
            compare(geometry.cell_wall_dist[i], static_cast<double>(mesh.cell_gid[i]) + 0.5);
    }
}

/// @brief Builds a geometry-only fixture for probing prescribed locations, without volume topology.
/// @param comm Partition communicator.
/// @param queries Local query points used as cell centroids.
/// @return Grouped mesh with a single selectable patch.
host::MeshPart probes(mpi::CommView comm, std::span<const Point> queries) {
    host::MeshPart mesh;
    mesh.rank = comm.rank();
    mesh.nprocs = comm.size();
    mesh.faces_grouped = true;
    mesh.patches.push_back({"wall", "", ""});
    mesh.n_cells = mesh.n_own = static_cast<LocalIndex>(queries.size());
    for (const auto& p : queries) {
        mesh.cell_centroid_x.push_back(p[0]);
        mesh.cell_centroid_y.push_back(p[1]);
        mesh.cell_centroid_z.push_back(p[2]);
    }
    return mesh;
}

/// @brief Appends a face with independent nodes and a centroid for sorting.
/// @param mesh Probe fixture.
/// @param vertices Oriented triangle or quadrilateral loop.
void face(host::MeshPart& mesh, std::initializer_list<Point> vertices) {
    Point centre{};
    for (const auto& p : vertices) {
        mesh.node_x.push_back(p[0]);
        mesh.node_y.push_back(p[1]);
        mesh.node_z.push_back(p[2]);
        mesh.face_nodes.push_back(mesh.n_nodes++);
        for (std::size_t i = 0; i < 3; ++i) centre[i] += p[i] / static_cast<GeometryReal>(vertices.size());
    }
    ++mesh.n_faces;
    mesh.face_nodes_offsets.push_back(mesh.face_nodes.size());
    mesh.face_patch.push_back(0);
    mesh.face_centroid_x.push_back(centre[0]);
    mesh.face_centroid_y.push_back(centre[1]);
    mesh.face_centroid_z.push_back(centre[2]);
    mesh.face_normal_x.push_back(0);
    mesh.face_normal_y.push_back(0);
    mesh.face_normal_z.push_back(1);
    mesh.face_area.push_back(1);
}

/// @brief Checks triangle features and the nonplanar quad fan using exact projection points.
/// @param comm Partition communicator.
void features(mpi::CommView comm) {
    host::MeshAuxGeometry geometry;
    host::MeshAuxConnectivity connectivity;
    constexpr std::array<std::uint8_t, 1> selected{1};
    const std::array<Point, 5> points{{{0.25, 0.25, 2}, {1, 1, 1}, {-1, -2, 2}, {0, 0, 0}, {0.5, -1, 0}}};
    auto mesh = probes(comm, points);
    if (comm.rank() == 0) face(mesh, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
    (void)geometry.add_wall_distance(mesh, connectivity, comm, selected, geometric);
    const std::array<double, 5> expected{2, std::sqrt(1.5), 3, 0, 1};
    for (std::size_t i = 0; i < points.size(); ++i) compare(geometry.cell_wall_dist[i], expected[i]);

    // The fan centre is (0,0,0). The first triangle lies in z=x and the probe projects to its interior.
    const std::array<Point, 2> warped{{{0, 0, 0}, {-0.125, -0.75, 0.125}}};
    mesh = probes(comm, warped);
    if (comm.rank() == comm.size() - 1) face(mesh, {{-1, -1, -1}, {1, -1, 1}, {1, 1, -1}, {-1, 1, 1}});
    (void)geometry.add_wall_distance(mesh, connectivity, comm, selected, geometric);
    compare(geometry.cell_wall_dist[0], 0);
    compare(geometry.cell_wall_dist[1], std::sqrt(2.0) / 8);
}

/// @brief Computes distance to a translated unit right triangle by clamping its planar projection.
/// @param point Query coordinates.
/// @param origin Right-angle vertex, with legs along the positive x and y axes.
/// @return Distance to the closed triangle.
double reference(const Point& point, const Point& origin) {
    const double x = point[0] - origin[0], y = point[1] - origin[1], z = point[2] - origin[2];
    double u = std::max(0.0, x), v = std::max(0.0, y);
    if (u + v > 1) {
        u = std::clamp((x - y + 1) / 2, 0.0, 1.0);
        v = 1 - u;
    }
    return std::hypot(x - u, y - v, z);
}

/// @brief Compares the distributed BVH with exhaustive search over competing disjoint walls.
/// @param comm Partition communicator.
void exhaustive(mpi::CommView comm) {
    std::vector<Point> points;
    for (int i = 0; i < 137; ++i)
        points.push_back({static_cast<GeometryReal>(i % 59) / 4,
                          static_cast<GeometryReal>(i % 23) / 4,
                          static_cast<GeometryReal>(i % 17) / 4});
    auto mesh = probes(comm, points);
    std::vector<double> expected(points.size(), std::numeric_limits<double>::infinity());
    for (int i = 0; i < 53; ++i) {
        const auto x = static_cast<GeometryReal>(i % 13);
        const auto y = static_cast<GeometryReal>(i / 13);
        const auto z = static_cast<GeometryReal>((i * 7) % 4);
        if (i % comm.size() == comm.rank()) face(mesh, {{x, y, z}, {x + 1, y, z}, {x, y + 1, z}});
        for (std::size_t j = 0; j < points.size(); ++j)
            expected[j] = std::min(expected[j], reference(points[j], {x, y, z}));
    }
    host::MeshAuxGeometry geometry;
    host::MeshAuxConnectivity connectivity;
    const std::array<std::uint8_t, 1> selected{1};
    const auto result = geometry.add_wall_distance(mesh, connectivity, comm, selected, geometric);
    check(result.unreachable_owned == 0, "All queries should reach a wall");
    for (std::size_t i = 0; i < points.size(); ++i) compare(geometry.cell_wall_dist[i], expected[i]);
}

/// @brief Exercises multiple asymmetric query batches and an exact full batch.
/// @param comm Partition communicator.
void batches(mpi::CommView comm) {
    for (const auto size : {4096u, 8201u}) {
        const std::vector<Point> points(comm.rank() == 0 ? 1u : size, Point{0.25, 0.25, 3});
        auto mesh = probes(comm, points);
        if (comm.rank() == 0) face(mesh, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
        host::MeshAuxGeometry geometry;
        host::MeshAuxConnectivity connectivity;
        const std::array<std::uint8_t, 1> selected{1};
        (void)geometry.add_wall_distance(mesh, connectivity, comm, selected, geometric);
        for (const auto d : geometry.cell_wall_dist) compare(d, 3);
    }
}

} // namespace

/// @brief Runs the wall-distance tests collectively.
/// @param argc Argument count.
/// @param argv Runtime arguments.
/// @return Test harness exit code.
int main(int argc, char** argv) {
    constexpr std::array cases{Case{"planes", planes}, Case{"features", features}, Case{"unlabelled", unlabelled},
                               Case{"exhaustive", exhaustive}, Case{"batches", batches}};
    return krona::test::host::run(argc, argv, "mesh.host.geometric_wall_distance", cases);
}
