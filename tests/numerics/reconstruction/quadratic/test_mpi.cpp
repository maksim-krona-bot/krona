#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include "fixture.hpp"
#include "mesh/host/fixtures.hpp"

#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/numerics/reconstruction/quadratic.hpp>
#include <krona/numerics/reconstruction/quadratic/host/mesh_stencil.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace krona;
using test::Exec;
namespace rec = numerics::reconstruction;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

/// @brief Splits a skewed box into two slabs using the normal mesh migration and halo construction.
mesh::host::MeshPart split_box(mpi::CommView comm) {
    constexpr int width = 4;
    const auto box = test::quadratic::box_mesh(width, false);
    mesh::host::ElementTable cells;
    std::vector<std::array<GeometryReal, 3>> points;
    for (std::size_t node = 0; node < box.node_x.size(); ++node)
        points.push_back({box.node_x[node], box.node_y[node], box.node_z[node]});
    for (std::size_t cell = 0; cell < box.cell_type.size(); ++cell) {
        const auto nodes = std::span(box.cell_nodes).subspan(
            box.cell_nodes_offsets[cell], box.cell_nodes_offsets[cell + 1] - box.cell_nodes_offsets[cell]);
        test::mesh_host::append(cells, box.cell_type[cell], nodes);
    }
    auto raw = test::mesh_host::distribute(comm, cells, points, {});
    auto topology = mesh::host::build_faces(raw, comm);
    std::vector<int> targets(raw.cells.size());
    for (std::size_t cell = 0; cell < targets.size(); ++cell) {
        const auto id = raw.global_cell_id(static_cast<LocalIndex>(cell));
        targets[cell] = id % width < width / 2 ? 0 : 1;
    }
    auto part = mesh::host::migrate_local_mesh(std::move(raw), std::move(topology.faces), targets, comm);
    (void)mesh::host::compute_mesh_geometry(part, comm);
    mesh::host::reorder_local_mesh(part);
    return part;
}

KOKKOS_INLINE_FUNCTION double polynomial(rec::Vector<double> p) {
    return p.x * p.x - 2 * p.y * p.y + 3 * p.z * p.z +
           4 * p.x * p.y - 5 * p.x * p.z + 6 * p.y * p.z + 3 * p.z;
}

/// @brief Reproduces two quadratic fields across the partition using the ordinary one-layer halo.
void distributed(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    test::equal(comm.size(), 2, "two MPI ranks");
    const auto part = split_box(comm);
    const auto owned = static_cast<std::size_t>(part.n_own);
    const auto cells = static_cast<std::size_t>(part.n_cells);
    const auto connectivity = mesh::host::build_aux_connectivity(part, mesh::AuxConnType::CellCellsByFace);
    const auto moments = mesh::host::build_aux_geometry(part, mesh::AuxGeomType::CellSecondMoments);
    test::equal(owned, std::size_t{32}, "owned slab");
    test::equal(cells - owned, std::size_t{16}, "one ghost layer");
    test::equal(connectivity.cell_cells_face_offsets.size(), owned + 1, "owned-only adjacency");

    const auto stencil = rec::build_mesh_quadratic_stencil(part, connectivity, moments);
    test::equal(stencil.owned_cells(), owned, "weights for owned cells");
    test::check(std::any_of(stencil.samples.begin(), stencil.samples.end(),
                            [&](LocalIndex cell) { return cell >= part.n_own; }), "ghost samples in the fit");
    for (const auto degree : stencil.degree)
        test::check(degree == rec::PolynomialDegree::Quadratic, "full quadratic fit");

    const rec::QuadraticPlan plan(stencil, exec);
    const mesh::device::MeshStorage<Exec> mesh_storage(part, {}, exec);
    const mesh::device::AuxGeometryStorage moment_storage(moments, exec);
    fields::FieldStorage<double, 2, Exec> field("averages", cells, fields::FieldLocation::Cell, exec);
    rec::QuadraticCoefficients<Exec, 2, double> coefficients(exec, cells);
    halo::Exchange<double, Exec> values_halo(mesh_storage.view(), mesh_storage.halo_plan(), comm, 71, exec);
    halo::Exchange<double, Exec> derivatives_halo(mesh_storage.view(), mesh_storage.halo_plan(), comm, 72, exec);
    values_halo.add_field(field.view());
    for (const auto& derivatives : coefficients.field_views())
        derivatives_halo.add_field(derivatives);
    values_halo.prepare();
    derivatives_halo.prepare();

    const auto mesh = mesh_storage.view();
    const auto cell_moments = moment_storage.view().cell_second_moments;
    const auto q = field.view();
    field.fill_async(exec, std::numeric_limits<double>::quiet_NaN());
    Kokkos::parallel_for("test/quadratic_averages", Policy(exec, 0, owned), KOKKOS_LAMBDA(std::size_t i) {
        const auto m = cell_moments(i);
        const rec::Vector<double> centre{mesh.geometry.cell_centroid_x(i), mesh.geometry.cell_centroid_y(i),
                                         mesh.geometry.cell_centroid_z(i)};
        const double average = polynomial(centre) + m.xx - 2 * m.yy + 3 * m.zz + 4 * m.xy - 5 * m.xz + 6 * m.yz;
        q(i, 0) = average;
        q(i, 1) = 1 - 0.5 * average;
    });
    values_halo.exchange();
    const auto values = fields::pack(q.as_const());
    rec::compute_quadratic_coefficients_async(exec, plan, values, coefficients);

    derivatives_halo.exchange();

    const auto formula = coefficients.formula(cell_moments);
    using Space = Exec::memory_space;
    Kokkos::View<double*[2], Space> traces("halo traces", cells);
    const rec::Vector<double> offset{0.03, -0.02, 0.05};
    Kokkos::parallel_for("test/halo_traces", Policy(exec, 0, cells), KOKKOS_LAMBDA(std::size_t i) {
        const auto trace = rec::evaluate_side<double>(formula, rec::PointSide<double>{i, offset}, values);
        traces(i, 0) = trace[0];
        traces(i, 1) = trace[1];
    });
    const auto host = test::host_snapshot(exec, traces);
    constexpr double tolerance = std::is_same_v<GeometryReal, float> ? 2e-6 : 2e-12;
    for (std::size_t i = 0; i < cells; ++i) {
        const rec::Vector<double> centre{part.cell_centroid_x[i], part.cell_centroid_y[i], part.cell_centroid_z[i]};
        const double exact = polynomial(centre + offset);
        test::near(host(i, 0), exact, tolerance, "first quadratic trace on an owned or ghost cell");
        test::near(host(i, 1), 1 - 0.5 * exact, tolerance, "second quadratic trace on an owned or ghost cell");
    }
}
} // namespace

/// @brief Runs the distributed quadratic reconstruction suite through the shared harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    const std::array cases{krona::test::Case{"quadratic_mpi", distributed}};
    return krona::test::run(argc, argv, "numerics.reconstruction", cases);
}
