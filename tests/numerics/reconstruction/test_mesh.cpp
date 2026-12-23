#include <harness/fixtures/line_mesh.hpp>
#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/fields/field_storage.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>

#include <array>

namespace {
using namespace krona;
namespace rec = numerics::reconstruction;
using test::Exec;
using Space = Exec::memory_space;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

/// @brief Checks mesh-based reconstruction and limiting locally or across two MPI ranks.
/// @param exec Execution-space instance running kernels and halo exchanges.
/// @param distributed True to run the two-rank halo-exchanged case.
void mesh_case(const Exec& exec, bool distributed) {
    const auto comm = mpi::CommView::world();
    test::equal(comm.size(), distributed ? 2 : 1, "number of ranks");
    constexpr int owned = 2;
    auto host = test::line_mesh(comm, owned * comm.rank(), owned, owned * comm.size());
    if (distributed) {
        // The first ghost follows the two owned cells. Exchange the cell touching the interface.
        host.nb_ranks = {1 - comm.rank()};
        host.send_offsets = host.recv_offsets = {0, 1};
        host.send_owned_local = {comm.rank() == 0 ? 1 : 0};
        host.recv_ghost_local = {owned};
    }
    using mesh::device::MeshData;
    const mesh::device::MeshStorage<Exec> storage(host, {.data = MeshData::FaceCells | MeshData::CellGeometry |
                                                               MeshData::FaceGeometry | MeshData::Halo}, exec);
    const auto host_incidence = test::line_incidence(host);
    const mesh::device::AuxConnectivityStorage<Exec> incidence(host_incidence, exec);
    const auto mesh = storage.view();
    const rec::StencilData data(mesh);
    const rec::MeshCellStencil cells(mesh, incidence.view());
    const auto local_cells = static_cast<std::size_t>(mesh.sizes.n_cells);
    const auto inner_faces = static_cast<std::size_t>(mesh.sizes.n_inner_faces);
    const auto faces = static_cast<std::size_t>(mesh.sizes.n_faces);

    using Scalar = fields::FieldStorage<double, 1, Exec>;
    Scalar values("cell and boundary values", cells.required_value_entries(), fields::FieldLocation::Custom, exec);
    Scalar factors("cell factors", local_cells, fields::FieldLocation::Custom, exec);
    fields::FieldStorage<double, 3, Exec> gradient("gradient", local_cells, fields::FieldLocation::Custom, exec);
    values.fill_async(exec, -99.0);
    gradient.fill_async(exec, -99.0);
    factors.fill_async(exec, -99.0);
    const auto q = values.view();
    const auto g = gradient.view();
    Kokkos::parallel_for("test/seed_owned_and_boundary", Policy(exec, 0, cells.required_value_entries()),
        KOKKOS_LAMBDA(std::size_t i) {
            if (i < owned) {
                q(i, 0) = 2 + 3 * static_cast<double>(mesh.geometry.cell_centroid_x(i));
                g(i, 0) = 3;
                g(i, 1) = 1;
                g(i, 2) = 0;
            } else if (i >= local_cells) {
                const auto face = i - local_cells + inner_faces;
                q(i, 0) = 2 + 3 * static_cast<double>(mesh.geometry.face_centroid_x(face)) +
                          static_cast<double>(mesh.geometry.face_centroid_y(face));
            }
        });
    if (distributed) {
        halo::Exchange<double, Exec> exchange(mesh, storage.halo_plan(), comm, 31, exec);
        exchange.add_field(q);
        exchange.prepare();
        exchange.exchange();
    }

    const auto packed = fields::pack(q).as_const();
    const auto slopes = rec::gradient_pack(g);
    // The limiter checks the line formula at inner points and the Taylor formula at physical faces.
    const rec::FaceTraces traces{rec::Trace{rec::LineSides{}, rec::Tvd{slopes}},
                                 rec::Trace{rec::PointSides{}, rec::Linear{slopes}}, data};
    rec::compute_limiters_async(exec, packed, cells, rec::FaceChecks{traces}, fields::pack(factors.view()));
    if (distributed) {
        halo::Exchange<double, Exec> exchange(mesh, storage.halo_plan(), comm, 32, exec);
        exchange.add_field(g);
        exchange.add_field(factors.view());
        exchange.prepare();
        exchange.exchange();
    }

    const auto limited = rec::limited(traces, fields::pack(factors.view()).as_const());
    limited.validate_inner<Exec>(packed);
    limited.validate_boundary<Exec>(packed);
    Kokkos::View<double**, Space> result("mesh traces", faces, 2);
    Kokkos::parallel_for("test/mesh_traces", Policy(exec, 0, faces), KOKKOS_LAMBDA(std::size_t face) {
        if (face < inner_faces) {
            // A tangential displacement also exercises the skew correction of the line formula.
            const rec::FacePoint<> point{face, {0, GeometryReal{0.25}, 0}, 1};
            const auto pair = limited.template inner_values<double>(packed, point);
            result(face, 0) = pair.left[0];
            result(face, 1) = pair.right[0];
        } else {
            const auto trace = limited.template boundary_values<double>(packed, rec::FacePoint<>{face});
            result(face, 0) = result(face, 1) = trace[0];
        }
    });
    const auto check = test::host_snapshot(exec, result);
    const auto factors_host = test::host_snapshot(exec, factors.view().kokkos_view());
    for (std::size_t cell = 0; cell < local_cells; ++cell)
        test::equal(factors_host(cell), 1.0, "owned and ghost affine factors");
    for (std::size_t face = 0; face < faces; ++face) {
        const double y = face < inner_faces ? 0.25 : static_cast<double>(host.face_centroid_y[face]);
        const double exact = 2.0 + 3.0 * static_cast<double>(host.face_centroid_x[face]) + y;
        test::near(check(face, 0), exact, 1e-13, "owner and physical affine state");
        test::near(check(face, 1), exact, 1e-13, "neighbour affine state after exchange");
    }
}

void local(const Exec& exec) { mesh_case(exec, false); }
void distributed(const Exec& exec) { mesh_case(exec, true); }
} // namespace

/// @brief Runs the local and distributed mesh reconstruction suite through the shared harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    const std::array cases{test::Case{"mesh", local}, test::Case{"distributed", distributed}};
    return test::run(argc, argv, "numerics.reconstruction", cases);
}
