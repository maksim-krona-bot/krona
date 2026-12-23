#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/mesh/host/mesh_part.hpp>
#include <krona/numerics/face_quadrature.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>

namespace {

using namespace krona;
using test::Exec;
namespace fq = numerics::face_quadrature;
using Vector = math::Vector3<double>;
using Space = Exec::memory_space;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
constexpr double tolerance = 64 * std::numeric_limits<GeometryReal>::epsilon();

constexpr std::array triangle_nodes{Vector{0, 0, 2}, Vector{1, 0, 2}, Vector{0, 1, 2}};
constexpr std::array quad_nodes{Vector{0, 0, 3}, Vector{2, 0, 3}, Vector{2, 1, 3}, Vector{0, 1, 3}};

/// @brief Appends one polygonal face and its vertices to a synthetic host mesh.
/// @param mesh Host mesh part receiving the vertices and face record.
/// @param vertices Ordered vertex coordinates defining the face loop.
/// @param midpoint Analytic face centroid.
/// @param normal Analytic unit face normal.
/// @param area Analytic face area.
void add_face(mesh::host::MeshPart& mesh, std::span<const Vector> vertices, Vector midpoint, Vector normal,
              double area) {
    for (const auto p : vertices) {
        const auto node = mesh.n_nodes++;
        mesh.face_nodes.push_back(node);
        mesh.node_gid.push_back(node);
        mesh.node_x.push_back(static_cast<GeometryReal>(p.x));
        mesh.node_y.push_back(static_cast<GeometryReal>(p.y));
        mesh.node_z.push_back(static_cast<GeometryReal>(p.z));
    }
    ++mesh.n_faces;
    mesh.face_nodes_offsets.push_back(mesh.face_nodes.size());
    mesh.face_type.push_back(vertices.size() == 3 ? mesh::CellType::TRI : mesh::CellType::QUAD);
    mesh.face_centroid_x.push_back(static_cast<GeometryReal>(midpoint.x));
    mesh.face_centroid_y.push_back(static_cast<GeometryReal>(midpoint.y));
    mesh.face_centroid_z.push_back(static_cast<GeometryReal>(midpoint.z));
    mesh.face_normal_x.push_back(static_cast<GeometryReal>(normal.x));
    mesh.face_normal_y.push_back(static_cast<GeometryReal>(normal.y));
    mesh.face_normal_z.push_back(static_cast<GeometryReal>(normal.z));
    mesh.face_area.push_back(static_cast<GeometryReal>(area));
}

/// @brief Evaluates the quadrature integral of `x^a y^b` on the first face of `mesh`.
/// @param rule Built face quadrature data.
/// @param mesh Host mesh part supplying the face centroid.
/// @param x Exponent of `x`.
/// @param y Exponent of `y`.
/// @return Quadrature approximation of the monomial integral.
double monomial_integral(const fq::FaceQuadratureData& rule, const mesh::host::MeshPart& mesh, int x, int y) {
    double sum = 0;
    for (const auto p : rule.points) {
        const double px = static_cast<double>(mesh.face_centroid_x[0]) + p.offset.x;
        const double py = static_cast<double>(mesh.face_centroid_y[0]) + p.offset.y;
        sum += p.weight * std::pow(px, x) * std::pow(py, y);
    }
    return sum;
}

/// @brief Verifies exact integration of degree-4 monomials on a reference triangle.
void triangle(const Exec&) {
    mesh::host::MeshPart mesh;
    add_face(mesh, triangle_nodes, {1.0/3, 1.0/3, 2}, {0, 0, 1}, 0.5);
    const auto rule = fq::build_face_quadrature(mesh);
    test::equal(rule.points.size(), std::size_t{6}, "triangle point count");

    // Exact moments on the unit reference triangle are a! b! / (a+b+2)!.
    constexpr std::array factorial{1, 1, 2, 6, 24, 120, 720};
    for (int x = 0; x <= 4; ++x) {
        for (int y = 0; x + y <= 4; ++y) {
            const double exact = static_cast<double>(factorial[x] * factorial[y]) / factorial[x+y+2];
            test::near(monomial_integral(rule, mesh, x, y), exact, tolerance, "triangle moment");
        }
    }
}

/// @brief Verifies exact integration on both a rectangle and a bilinear trapezoid.
void quad(const Exec&) {
    mesh::host::MeshPart rectangle;
    add_face(rectangle, quad_nodes, {1, 0.5, 3}, {0, 0, 1}, 2);
    const auto rule = fq::build_face_quadrature(rectangle);
    test::equal(rule.points.size(), std::size_t{4}, "parallelogram point count");
    for (int x = 0; x <= 3; ++x) {
        for (int y = 0; y <= 3; ++y) {
            const double exact = std::pow(2., x + 1) / ((x + 1) * (y + 1));
            test::near(monomial_integral(rule, rectangle, x, y), exact, tolerance, "rectangle moment");
        }
    }

    mesh::host::MeshPart trapezoid;
    constexpr std::array nodes{Vector{0, 0, 0}, Vector{1, 0, 0}, Vector{1, 2, 0}, Vector{0, 1, 0}};
    add_face(trapezoid, nodes, {5.0/9, 7.0/9, 0}, {0, 0, 1}, 1.5);
    const auto general = fq::build_face_quadrature(trapezoid);
    test::equal(general.points.size(), std::size_t{9}, "bilinear quad point count");
    // Integrate over y in [0, 1+x] and expand the resulting power of 1+x.
    for (int x = 0; x <= 4; ++x) {
        for (int y = 0; x + y <= 4; ++y) {
            double exact = 0;
            int binomial = 1;
            for (int k = 0; k <= y + 1; ++k) {
                exact += static_cast<double>(binomial) / (x + k + 1);
                binomial = binomial * (y + 1 - k) / (k + 1);
            }
            test::near(monomial_integral(general, trapezoid, x, y), exact / (y + 1), tolerance, "trapezoid moment");
        }
    }
}

/// @brief Verifies slot invariance under reversed winding and projected area of a warped quad.
void warped(const Exec&) {
    constexpr std::array nodes{Vector{0, 0, 0}, Vector{1, 0, 0}, Vector{1, 1, 0.25}, Vector{0, 1, 0}};
    const Vector exact_area{-0.125, -0.125, 1};
    mesh::host::MeshPart mesh;
    add_face(mesh, nodes, {0.5, 0.5, 0.0625}, exact_area / exact_area.norm(), exact_area.norm());
    const auto rule = fq::build_face_quadrature(mesh);

    // Simulate the other owner of a cut face with reversed winding and different local node IDs.
    auto other = mesh;
    std::reverse(other.face_nodes.begin(), other.face_nodes.end());
    std::rotate(other.face_nodes.begin(), other.face_nodes.begin() + 1, other.face_nodes.end());
    for (auto& node : other.face_nodes) node = other.n_nodes - 1 - node;
    std::reverse(other.node_gid.begin(), other.node_gid.end());
    std::reverse(other.node_x.begin(), other.node_x.end());
    std::reverse(other.node_y.begin(), other.node_y.end());
    std::reverse(other.node_z.begin(), other.node_z.end());
    other.face_normal_x[0] *= -1;
    other.face_normal_y[0] *= -1;
    other.face_normal_z[0] *= -1;
    const auto reversed = fq::build_face_quadrature(other);
    double projected_area = 0;
    test::equal(rule.points.size(), std::size_t{9}, "warped quad point count");
    test::equal(reversed.points.size(), rule.points.size(), "mirrored point count");
    for (std::size_t i = 0; i < rule.points.size(); ++i) {
        const auto a = rule.points[i], b = reversed.points[i];
        test::equal(a.weight, b.weight, "matching area weight by slot");
        test::equal((a.offset - b.offset).norm2(), GeometryReal{0}, "matching point by slot");
        projected_area += a.weight;
    }
    test::near(projected_area, exact_area.norm(), tolerance, "projected area of a warped face");
}

/// @brief Minimal face-geometry view bundle consumed by quadrature rule adapters.
struct Geometry {
    Kokkos::View<GeometryReal*, Space> face_area;     ///< Face areas.
    Kokkos::View<GeometryReal*, Space> face_normal_x; ///< Face normal x-components.
    Kokkos::View<GeometryReal*, Space> face_normal_y; ///< Face normal y-components.
    Kokkos::View<GeometryReal*, Space> face_normal_z; ///< Face normal z-components.
};

/// @brief Evaluates point counts and oriented projected areas on device for a quadrature rule.
/// @tparam Rule Device quadrature rule type (`FaceQuadratureView` or `CentroidRule`).
/// @param exec Execution-space instance running the check kernel.
/// @param rule Prepared rule bound to the two-face test geometry.
/// @param first_count Expected quadrature point count for face 0.
/// @param second_count Expected quadrature point count for face 1.
template<class Rule>
void check_device_rule(const Exec& exec, Rule rule, std::size_t first_count, std::size_t second_count) {
    test::equal(rule.size(), std::size_t{2}, "prepared face count");
    Kokkos::View<double*[2], Space> result("face quadrature test", 2);
    Kokkos::parallel_for(Policy(exec, 0, 2), KOKKOS_LAMBDA(std::size_t face) {
        const auto count = rule.point_count(face);
        double area = 0;
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto p = rule.point(face, slot);
            area += p.weight * p.normal.z;
        }
        result(face, 0) = static_cast<double>(count);
        result(face, 1) = area;
    });
    const auto host = test::host_snapshot(exec, result);
    test::equal(host(0, 0), static_cast<double>(first_count), "first sample count on device");
    test::equal(host(1, 0), static_cast<double>(second_count), "second sample count on device");
    test::near(host(0, 1), 0.5, tolerance, "first face area on device");
    test::near(host(1, 1), -2.0, tolerance, "second oriented face area on device");
}

/// @brief Verifies device storage, centroid rule fallback, and empty-partition handling.
/// @param exec Execution-space instance used to upload geometry and run checks.
void prepared(const Exec& exec) {
    mesh::host::MeshPart mesh;
    add_face(mesh, triangle_nodes, {1.0/3, 1.0/3, 2}, {0, 0, 1}, 0.5);
    add_face(mesh, quad_nodes, {1, 0.5, 3}, {0, 0, 1}, 2);
    using Array = Kokkos::View<GeometryReal*, Space>;
    const Geometry geometry{Array("area", 2), Array("nx", 2), Array("ny", 2), Array("nz", 2)};
    auto areas = Kokkos::create_mirror(geometry.face_area);
    areas(0) = 0.5;
    areas(1) = 2;
    Kokkos::deep_copy(exec, geometry.face_area, areas);
    Kokkos::deep_copy(exec, geometry.face_normal_x, GeometryReal{0});
    Kokkos::deep_copy(exec, geometry.face_normal_y, GeometryReal{0});
    auto normals_z = Kokkos::create_mirror(geometry.face_normal_z);
    normals_z(0) = 1;
    normals_z(1) = -1;
    Kokkos::deep_copy(exec, geometry.face_normal_z, normals_z);

    const fq::FaceQuadratureStorage prepared(fq::build_face_quadrature(mesh), exec);
    check_device_rule(exec, prepared.view(geometry), 6, 4);
    check_device_rule(exec, fq::CentroidRule{geometry}, 1, 1);

    const fq::FaceQuadratureStorage empty(fq::build_face_quadrature({}), exec);
    test::equal(empty.view(Geometry{}).size(), std::size_t{0}, "empty partition");
}

} // namespace

/// @brief Runs the face-quadrature suite through the shared test harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    const std::array cases{krona::test::Case{"triangle", triangle}, krona::test::Case{"quad", quad},
                           krona::test::Case{"warped", warped}, krona::test::Case{"prepared", prepared}};
    return krona::test::run(argc, argv, "numerics.face_quadrature", cases);
}
