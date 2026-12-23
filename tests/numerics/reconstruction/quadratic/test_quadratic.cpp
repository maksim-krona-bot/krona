#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include "fixture.hpp"

#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/validation.hpp>
#include <krona/numerics/reconstruction/quadratic/host/mesh_stencil.hpp>
#include <krona/numerics/reconstruction/quadratic.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>

#include <vector>

namespace {
using namespace krona;
namespace rec = numerics::reconstruction;
using test::Exec;
using Space = Exec::memory_space;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

constexpr auto moments_flag = mesh::AuxGeomType::CellSecondMoments;
constexpr bool single_geometry = std::is_same_v<GeometryReal, float>;

/// @brief Reads the test cell centroid and moments from their production caches.
rec::CellVolumeMoments cell_geometry(const mesh::host::MeshPart& part,
                                     const mesh::host::MeshAuxGeometry& auxiliary, std::size_t cell) {
    const auto& m = auxiliary.cell_second_moments[cell];
    return {{part.cell_centroid_x[cell], part.cell_centroid_y[cell], part.cell_centroid_z[cell]},
            {m.xx, m.yy, m.zz, m.xy, m.xz, m.yz}};
}

/// @brief Tests analytic tetrahedron moments and all six moments of a sheared brick.
void moments(const Exec&) {
    mesh::host::MeshPart tetra;
    tetra.n_own = tetra.n_cells = 1;
    tetra.n_nodes = tetra.n_nodes_own = 4;
    tetra.cell_gid = {0};
    tetra.cell_type = {mesh::CellType::TET};
    tetra.cell_nodes = {0, 1, 2, 3};
    tetra.cell_nodes_offsets = {0, 4};
    tetra.node_x = {0, 1, 0, 0};
    tetra.node_y = {0, 0, 1, 0};
    tetra.node_z = {0, 0, 0, 1};
    (void)mesh::host::compute_mesh_geometry(tetra);
    const auto tetra_aux = mesh::host::build_aux_geometry(tetra, moments_flag);
    test::check(tetra_aux.has_cell_second_moments() && tetra_aux.face_cell_dist.empty(),
                "Moments are available without face metrics or grouped faces");
    const auto t = cell_geometry(tetra, tetra_aux, 0);
    constexpr double tolerance = single_geometry ? 5e-9 : 1e-14;
    test::near(t.centroid.x, 0.25, 1e-14, "unit tetrahedron centroid");
    test::near(t.second.xx, 3.0 / 80.0, tolerance, "unit tetrahedron variance");
    test::near(t.second.xy, -1.0 / 80.0, tolerance, "unit tetrahedron covariance");

    const auto brick = test::quadratic::box_mesh(1, false);
    const auto brick_aux = mesh::host::build_aux_geometry(brick, moments_flag);
    const auto hex = cell_geometry(brick, brick_aux, 0);
    test::near(hex.centroid.x, 0.625, 1e-14, "sheared brick centroid");
    test::near(hex.second.xx, (1.0 + 0.25 * 0.25) / 12.0, tolerance, "sheared brick xx moment");
    test::near(hex.second.yy, (1.0 + 0.125 * 0.125) / 12.0, tolerance, "sheared brick yy moment");
    test::near(hex.second.zz, 1.0 / 12.0, tolerance, "sheared brick zz moment");
    test::near(hex.second.xy, 0.25 / 12.0, tolerance, "sheared brick xy moment");
    test::near(hex.second.xz, 0.0, tolerance, "sheared brick xz moment");
    test::near(hex.second.yz, 0.125 / 12.0, tolerance, "sheared brick yz moment");
}

KOKKOS_INLINE_FUNCTION double polynomial(rec::Vector<double> p, double c) {
    return c + (1 + c) * p.x - 2 * p.y + p.z + p.x * p.x - 2 * p.y * p.y + 3 * p.z * p.z +
           4 * p.x * p.y - 5 * p.x * p.z + 6 * p.y * p.z;
}

double mean_polynomial(const rec::CellVolumeMoments& cell, double c) {
    const auto m = cell.second;
    return polynomial(cell.centroid, c) + m.xx - 2 * m.yy + 3 * m.zz + 4 * m.xy - 5 * m.xz + 6 * m.yz;
}

/// @brief Independently integrates a quadratic on a tetrahedron using a degree-two volume rule.
double tetrahedron_average(const mesh::host::MeshPart& part, std::size_t cell, double component) {
    std::array<rec::Vector<double>, 4> vertices{};
    rec::Vector<double> sum{};
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const auto node = static_cast<std::size_t>(part.cell_nodes[part.cell_nodes_offsets[cell] + i]);
        vertices[i] = {part.node_x[node], part.node_y[node], part.node_z[node]};
        sum += vertices[i];
    }
    const double minor_weight = (5.0 - std::sqrt(5.0)) / 20.0;
    const double difference = std::sqrt(5.0) / 5.0;
    double mean = 0;
    for (const auto point : vertices)
        mean += polynomial(sum * minor_weight + point * difference, component) * 0.25;
    return mean;
}

/// @brief Verifies the complete fit and trace path on real one-sided and interior stencils.
template <std::size_t N, class WeightReal = GeometryReal>
void reproduce(const Exec& exec, bool tetrahedra) {
    const auto mesh = test::quadratic::box_mesh(4, tetrahedra);
    const auto adjacency = mesh::host::build_aux_connectivity(mesh, mesh::AuxConnType::CellCellsByFace);
    const auto auxiliary = mesh::host::build_aux_geometry(mesh, moments_flag);
    const auto stencil = rec::build_mesh_quadratic_stencil(mesh, adjacency, auxiliary);
    const rec::QuadraticPlan<Exec, WeightReal> plan(stencil, exec);
    static_assert(std::is_same_v<decltype(plan.view().weights(0)[0]), const WeightReal&>);
    const mesh::device::AuxGeometryStorage geometry_storage(auxiliary, exec);
    const mesh::device::MeshStorage mesh_storage(mesh, {.data = mesh::device::MeshData::CellGeometry}, exec);
    const auto validation = mesh::device::validation::validate<
        mesh::device::MeshData::CellGeometry, mesh::AuxConnType::None, moments_flag>(
            exec, mesh_storage.view(), {}, geometry_storage.view());
    test::check(validation.shapes == 0 && validation.cells == 0, "Device mesh geometry and moments are valid");
    const auto cells = stencil.owned_cells();
    const auto faces = mesh.face_owner.size();
    for (std::size_t i = 0; i < cells; ++i)
        test::check(stencil.degree[i] == rec::PolynomialDegree::Quadratic, "full 3D fit on test mesh");

    fields::FieldStorage<double, static_cast<int>(N), Exec> data("polynomial averages", cells,
                                                                fields::FieldLocation::Custom, exec);
    const auto values = fields::pack(data.view());
    auto averages = Kokkos::create_mirror(data.view().kokkos_view());
    for (std::size_t i = 0; i < cells; ++i) {
        for (std::size_t c = 0; c < N; ++c) {
            const double component = static_cast<double>(c);
            const double mean = tetrahedra ? tetrahedron_average(mesh, i, component)
                                          : mean_polynomial(cell_geometry(mesh, auxiliary, i), component);
            if constexpr (N == 1)
                averages(i) = mean;
            else
                averages(i, c) = mean;
        }
    }

    // Evaluate from the owning cell at the actual centroid and another point on every face.
    Kokkos::View<rec::PointSide<double>*, Space> points("face test points", 2 * faces);
    auto points_host = Kokkos::create_mirror(points);
    for (std::size_t face = 0; face < faces; ++face) {
        const auto cell = static_cast<std::size_t>(mesh.face_owner[face]);
        const rec::Vector<double> centroid{mesh.face_centroid_x[face], mesh.face_centroid_y[face],
                                           mesh.face_centroid_z[face]};
        const auto vertex = static_cast<std::size_t>(mesh.face_nodes[mesh.face_nodes_offsets[face]]);
        const rec::Vector<double> node{mesh.node_x[vertex], mesh.node_y[vertex], mesh.node_z[vertex]};
        const auto base = cell_geometry(mesh, auxiliary, cell).centroid;
        points_host(2 * face) = {cell, centroid - base};
        points_host(2 * face + 1) = {cell, (centroid * 0.75 + node * 0.25) - base};
    }
    Kokkos::deep_copy(exec, data.view().kokkos_view(), averages);
    Kokkos::deep_copy(exec, points, points_host);
    rec::QuadraticCoefficients<Exec, N, double> coefficients(exec, cells);
    rec::compute_quadratic_coefficients_async<double>(exec, plan, values.as_const(), coefficients);
    const auto formula = coefficients.formula(geometry_storage.view().cell_second_moments);
    Kokkos::View<double**, Space> result("reconstructed values", 2 * faces, N);
    Kokkos::parallel_for("test/quadratic_traces", Policy(exec, 0, 2 * faces), KOKKOS_LAMBDA(std::size_t i) {
        const auto state = rec::evaluate_side<double>(formula, points(i), values);
        for (std::size_t c = 0; c < N; ++c)
            result(i, c) = state[c];
    });

    const auto host = test::host_snapshot(exec, result);
    constexpr bool single_weights = std::is_same_v<WeightReal, float>;
    constexpr double tolerance = single_geometry || single_weights ? 2e-6 : 5e-12;
    for (std::size_t i = 0; i < 2 * faces; ++i) {
        const auto p = points_host(i);
        const auto x = cell_geometry(mesh, auxiliary, p.cell).centroid + p.offset;
        for (std::size_t c = 0; c < N; ++c)
            test::near(host(i, c), polynomial(x, static_cast<double>(c)),
                       tolerance, "exact 3D quadratic trace");
    }
}

void exactness(const Exec& exec) {
    reproduce<1>(exec, true);
    reproduce<5>(exec, false);
    if constexpr (!single_geometry)
        reproduce<5, float>(exec, false);
}

/// @brief Checks smooth face-state rates using exact analytic averages on sheared bricks.
double smooth_error(const Exec& exec, int width) {
    const auto mesh = test::quadratic::box_mesh(width, false);
    const auto adjacency = mesh::host::build_aux_connectivity(mesh, mesh::AuxConnType::CellCellsByFace);
    const auto auxiliary = mesh::host::build_aux_geometry(mesh, moments_flag);
    const auto stencil = rec::build_mesh_quadratic_stencil(mesh, adjacency, auxiliary);
    const rec::QuadraticPlan plan(stencil, exec);
    const mesh::device::AuxGeometryStorage geometry_storage(auxiliary, exec);
    const auto cells = stencil.owned_cells();
    const rec::Vector<double> frequency{1.5, 2.25, -1.25};
    const double half = 0.5 / width;
    const auto sinc = [](double x) { return std::sin(x) / x; };
    const double average_scale = sinc(half * frequency.x) *
                                 sinc(half * (0.25 * frequency.x + frequency.y)) *
                                 sinc(half * (0.125 * frequency.y + frequency.z));

    Kokkos::View<double*, Space> values("smooth averages", cells);
    Kokkos::View<rec::PointSide<double>*, Space> points("centres of faces", mesh.face_owner.size());
    auto host_values = Kokkos::create_mirror(values);
    auto host_points = Kokkos::create_mirror(points);
    for (std::size_t i = 0; i < cells; ++i)
        host_values(i) = average_scale * std::sin(math::dot(frequency, cell_geometry(mesh, auxiliary, i).centroid));
    for (std::size_t f = 0; f < mesh.face_owner.size(); ++f) {
        const auto cell = static_cast<std::size_t>(mesh.face_owner[f]);
        const rec::Vector<double> x{mesh.face_centroid_x[f], mesh.face_centroid_y[f], mesh.face_centroid_z[f]};
        host_points(f) = {cell, x - cell_geometry(mesh, auxiliary, cell).centroid};
    }
    Kokkos::deep_copy(exec, values, host_values);
    Kokkos::deep_copy(exec, points, host_points);
    const auto pack = fields::pack(values).as_const();
    rec::QuadraticCoefficients<Exec, 1, double> coefficients(exec, cells);
    rec::compute_quadratic_coefficients_async<double>(exec, plan, pack, coefficients);
    const auto formula = coefficients.formula(geometry_storage.view().cell_second_moments);
    Kokkos::View<double*, Space> traces("smooth face values", points.extent(0));
    Kokkos::parallel_for("test/smooth_traces", Policy(exec, 0, points.extent(0)), KOKKOS_LAMBDA(std::size_t i) {
        traces(i) = rec::evaluate_side<double>(formula, points(i), pack)[0];
    });

    const auto host = test::host_snapshot(exec, traces);
    double sum = 0;
    for (std::size_t i = 0; i < host.extent(0); ++i) {
        const auto p = host_points(i);
        const auto x = cell_geometry(mesh, auxiliary, p.cell).centroid + p.offset;
        const double error = host(i) - std::sin(math::dot(frequency, x));
        sum += error * error;
    }
    return std::sqrt(sum / static_cast<double>(host.extent(0)));
}

void convergence(const Exec& exec) {
    const auto coarse = smooth_error(exec, 6);
    const auto medium = smooth_error(exec, 12);
    const auto fine = smooth_error(exec, 24);
    const double first_rate = std::log2(coarse / medium);
    const double second_rate = std::log2(medium / fine);
    std::cout << "Face RMS rates: " << first_rate << ", " << second_rate << '\n';
    test::check(first_rate > 2.65 && second_rate > 2.75, "expected near third-order face convergence");
}

/// @brief Checks geometry-driven fallback through linear, then constant fits.
void fallback(const Exec& exec) {
    const auto mesh = test::quadratic::box_mesh(2, false);
    const auto adjacency = mesh::host::build_aux_connectivity(mesh, mesh::AuxConnType::CellCellsByFace);
    const auto auxiliary = mesh::host::build_aux_geometry(mesh, moments_flag);
    const auto linear = rec::build_mesh_quadratic_stencil(mesh, adjacency, auxiliary);
    for (auto degree : linear.degree)
        test::check(degree == rec::PolynomialDegree::Linear, "three-dimensional linear fallback");
    const auto constant = rec::build_mesh_quadratic_stencil(mesh, adjacency, auxiliary, {.max_rings = 0});
    test::check(constant.samples.empty(), "constant fallback has no samples");
    for (auto degree : constant.degree)
        test::check(degree == rec::PolynomialDegree::Constant, "constant fallback degree");

    const rec::QuadraticPlan plan(constant, exec);
    Kokkos::View<double*, Space> values("constant fallback input", plan.owned_cells());
    Kokkos::deep_copy(exec, values, 3.0);
    const auto pack = fields::pack(values);
    rec::QuadraticCoefficients<Exec, 1, double> output(exec, plan.owned_cells());
    const auto field = output.field_views()[0].as_const().kokkos_view();
    rec::compute_quadratic_coefficients_async(exec, plan, pack, output);
    const auto constant_coefficients = test::host_snapshot(exec, field);
    for (int c = 0; c < 9; ++c)
        test::equal(constant_coefficients(0, c), 0.0, "constant fit derivative");

    auto host_values = Kokkos::create_mirror(values);
    for (std::size_t i = 0; i < host_values.extent(0); ++i)
        host_values(i) = mesh.cell_centroid_x[i] - 2.0 * mesh.cell_centroid_y[i] + 3.0 * mesh.cell_centroid_z[i];
    Kokkos::deep_copy(exec, values, host_values);
    const rec::QuadraticPlan linear_plan(linear, exec);
    rec::compute_quadratic_coefficients_async(exec, linear_plan, pack, output);
    const auto linear_coefficients = test::host_snapshot(exec, field);
    test::near(linear_coefficients(0, 0), 1.0, 1e-13, "linear fallback gradient x");
    test::near(linear_coefficients(0, 1), -2.0, 1e-13, "linear fallback gradient y");
    test::near(linear_coefficients(0, 2), 3.0, 1e-13, "linear fallback gradient z");
    for (int c = 3; c < 9; ++c)
        test::equal(linear_coefficients(0, c), 0.0, "linear fallback Hessian");
}

/// @brief Fits one owned cell using explicitly supplied geometry and values beyond its owned prefix.
void imported_samples(const Exec& exec) {
    const auto mesh = test::quadratic::box_mesh(4, false);
    const auto adjacency = mesh::host::build_aux_connectivity(mesh, mesh::AuxConnType::CellCellsByFace);
    const auto auxiliary = mesh::host::build_aux_geometry(mesh, moments_flag);
    const auto full = rec::build_mesh_quadratic_stencil(mesh, adjacency, auxiliary);
    std::vector<rec::CellVolumeMoments> geometry(full.owned_cells());
    for (std::size_t i = 0; i < geometry.size(); ++i)
        geometry[i] = cell_geometry(mesh, auxiliary, i);
    const auto subset = rec::build_quadratic_stencil(
        geometry, {adjacency.cell_cells_face_offsets, adjacency.cell_cells_face}, 1);
    test::check(subset.degree[0] == rec::PolynomialDegree::Quadratic, "imported cells complete the fit");
    test::equal(subset.samples.size(), full.offsets[1], "same stencil regardless of owned prefix");

    const rec::QuadraticPlan plan(subset, exec);
    test::check(plan.required_value_entries() > 1, "fit requires imported averages");
    Kokkos::View<StorageReal*, Space> values("owned plus provided remote values", geometry.size());
    auto host = Kokkos::create_mirror(values);
    for (std::size_t i = 0; i < geometry.size(); ++i)
        host(i) = static_cast<StorageReal>(mean_polynomial(geometry[i], 0));
    Kokkos::deep_copy(exec, values, host);
    rec::QuadraticCoefficients<Exec, 1, double> output(exec, 1);
    rec::compute_quadratic_coefficients_async(exec, plan, fields::pack(values).as_const(), output);
    const auto derivatives = test::host_snapshot(exec, output.field_views()[0].kokkos_view());
    constexpr double tolerance = std::is_same_v<StorageReal, float> ? 5e-5 : 1e-12;
    test::near(derivatives(0, 6), 4.0, tolerance, "xy derivative from imported averages");
}
} // namespace

/// @brief Runs the quadratic reconstruction suite through the shared harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    const std::array cases{test::Case{"quadratic_moments", moments}, test::Case{"quadratic_exactness", exactness},
                           test::Case{"quadratic_convergence", convergence}, test::Case{"quadratic_fallback", fallback},
                           test::Case{"quadratic_imported_samples", imported_samples}};
    return test::run(argc, argv, "numerics.reconstruction", cases);
}
