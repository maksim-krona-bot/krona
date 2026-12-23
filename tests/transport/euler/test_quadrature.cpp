#include <harness/runner.hpp>
#include "fixture.hpp"

#include <krona/mpi/collectives.hpp>
#include <krona/numerics/face_quadrature.hpp>

#include <array>

namespace {

using namespace euler_test;
using krona::test::equal;
using krona::test::near;
namespace fq = krona::numerics::face_quadrature;
using G = krona::GeometryReal;

/// @brief Adds the rectangular face vertices omitted by the line-mesh fixture.
auto rectangle_quadrature(krona::mesh::host::MeshPart mesh) {
    using Vector = krona::math::Vector3<G>;
    for (std::size_t f = 0; f < mesh.face_owner.size(); ++f) {
        const Vector center{mesh.face_centroid_x[f], mesh.face_centroid_y[f], mesh.face_centroid_z[f]};
        const Vector first = mesh.face_normal_x[f] != G{0} ? Vector{0, G{0.5}, 0} : Vector{G{0.5}, 0, 0};
        const Vector second = mesh.face_normal_z[f] != G{0} ? Vector{0, G{0.5}, 0} : Vector{0, 0, 1};
        for (const auto point : {center - first - second, center + first - second,
                                 center + first + second, center - first + second}) {
            const auto node = mesh.n_nodes++;
            mesh.face_nodes.push_back(node);
            mesh.node_gid.push_back(node);
            mesh.node_x.push_back(point.x);
            mesh.node_y.push_back(point.y);
            mesh.node_z.push_back(point.z);
        }
        mesh.face_type.push_back(krona::mesh::CellType::QUAD);
        mesh.face_nodes_offsets.push_back(mesh.face_nodes.size());
    }
    return fq::build_face_quadrature(mesh);
}

template<class Real>
KOKKOS_INLINE_FUNCTION Real transverse_pressure(Real y) {
    return Real{0.75} + Real{0.5} * y + Real{3} * y * y;
}

/// @brief Reconstructs the exact pressure polynomial from its unit cell average.
struct TransversePressure {
    bool reject_upper = false;

    template<class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION Real increment(const Side& side, const Values&, std::size_t component) const {
        if (component != 0) return Real{0};
        const auto y = static_cast<Real>(side.offset.y);
        if (reject_upper && y > Real{0}) return Real{-2};
        return transverse_pressure(y) - Real{1};
    }
};

/// @brief Supplies the same pressure on the inlet and counts actual profile evaluations.
struct InletPressure {
    Kokkos::View<int*, Space> calls;

    KOKKOS_INLINE_FUNCTION R operator()(const krona::boundary::FaceContext<R>& context) const {
        ++calls(context.face);
        return transverse_pressure(context.y);
    }
};

/// @brief Checks all five residual components against the exact integrated face fluxes.
template<class Snapshot>
void check_residual(const Grid& grid, const Snapshot& residual, bool inner, bool physical) {
    const auto& mesh = grid.host;
    const eu::Thermodynamics law{gas()};
    for (std::size_t cell = 0; cell < residual.extent(0); ++cell) {
        krona::flow::Flux<R> reference{};
        for (auto k = grid.cache.cell_faces_offsets[cell]; k < grid.cache.cell_faces_offsets[cell + 1]; ++k) {
            const auto index = grid.cache.cell_faces[k];
            const bool boundary = index >= mesh.n_inner_faces;
            if (boundary ? !physical : !inner) continue;
            const auto f = static_cast<std::size_t>(index);
            const auto normal = ri::Vector<R>{static_cast<R>(mesh.face_normal_x[f]),
                static_cast<R>(mesh.face_normal_y[f]), static_cast<R>(mesh.face_normal_z[f])};
            // With constant T and velocity, the physical flux is linear in pressure.
            // The y-normal faces have constant y. The other faces average p to one.
            auto q = profile(0.);
            if (normal.y != R{0}) q.pressure = transverse_pressure(static_cast<R>(mesh.face_centroid_y[f]));
            const R sign = mesh.face_owner[f] == static_cast<krona::LocalIndex>(cell) ? R{-1} : R{1};
            reference = reference + ri::physical_flux(law(q), normal) * (sign * static_cast<R>(mesh.face_area[f]));
        }
        const std::array exact{reference.mass, reference.momentum.x, reference.momentum.y,
                               reference.momentum.z, reference.energy};
        for (std::size_t c = 0; c < exact.size(); ++c)
            near(residual(cell, c), static_cast<double>(exact[c]), tolerance(), "integrated Euler flux");
    }
}

void quadrature(const Exec& exec) {
    const auto comm = krona::mpi::CommView::world();
    Grid grid(comm, exec, 2 * comm.rank(), 2, 2 * comm.size(), false, 1., 2.);
    Fields<> fields(grid, exec);
    fields.initialize(grid, exec);
    const fq::FaceQuadratureStorage storage(rectangle_quadrature(grid.host), exec);
    const auto rule = storage.view(grid.storage.view().geometry);
    const eu::EulerOperator op{grid.plan, eu::Thermodynamics{gas()}};
    eu::AssemblyStatus<Exec> status(exec);
    const krona::boundary::BoundaryLayout<Exec, R> layout(grid.host, grid.storage.view(), exec);

    Boundary uniform_boundary(layout, Model{gas(), {}});
    open_boundaries(uniform_boundary);
    uniform_boundary.finalize();
    status.begin_async();
    op.add_residual_async(fields.reconstruction(grid), fields.output(), uniform_boundary, status,
                          eu::EvaluatedExterior<>{}, R{0}, {}, rule);
    equal(eu::assembly_report(status.check()).reconstruction_fallbacks, 0ULL, "uniform quadrature fallback count");
    const auto uniform = fields.snapshot();
    for (std::size_t i = 0; i < uniform.extent(0); ++i)
        for (std::size_t c = 0; c < 5; ++c)
            near(uniform(i, c), 0., tolerance(), "quadrature preserves a free stream");

    Kokkos::View<int*, Space> calls("inlet point evaluations", grid.host.n_faces);
    const auto inlet = ph::supersonic_inlet<R>(InletPressure{calls}, R{1}, ph::Vector<R>{3, 0, 0});
    ph::Manager<Model, Exec, R, decltype(inlet)> boundary(layout, Model{gas(), {}});
    boundary.set(0, inlet);
    boundary.set(1, ph::SupersonicOutlet{});
    boundary.set(2, ph::Symmetry{});
    boundary.finalize();
    const rec::StencilData<Space, R> stencil(grid.storage.view());
    const auto reconstruction = eu::Reconstruction{krona::test::mesh_traces(stencil, TransversePressure{}),
                                                   fields.cell_primitives(grid)};

    fields.zero(exec);
    status.begin_async();
    op.add_inner_residual_async(reconstruction, fields.output(), status, {}, {}, rule);
    (void)status.check();
    const auto inner = fields.snapshot();
    check_residual(grid, inner, true, false);
    for (std::size_t c = 0; c < 5; ++c) {
        const double global = krona::mpi::allreduce<krona::mpi::Reduction::sum>(comm, inner(0, c) + inner(1, c));
        near(global, 0., tolerance(), "quadrature conserves flux across shared faces");
    }

    status.begin_async();
    op.add_boundary_residual_async(reconstruction, fields.output(), boundary, status,
                                   eu::EvaluatedExterior<>{}, R{0}, {}, rule);
    (void)status.check();
    const auto combined = fields.snapshot();
    check_residual(grid, combined, true, true);
    if (comm.rank() == 0) {
        const auto host_calls = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, calls);
        const auto face = layout.catalog().patches()[0].range.begin;
        equal(host_calls(face), 4, "each inlet point samples the boundary profile");
    }

    fields.zero(exec);
    status.begin_async();
    op.add_residual_async(reconstruction, fields.output(), boundary, status, eu::EvaluatedExterior<>{}, R{0}, {}, rule);
    (void)status.check();
    check_residual(grid, fields.snapshot(), true, true);

    // The same inner face is visited by both owned rows. Two points per visit fall back on each side.
    fields.zero(exec);
    status.begin_async();
    const auto bad = eu::Reconstruction{krona::test::mesh_traces(stencil, TransversePressure{true}),
                                        fields.cell_primitives(grid)};
    op.add_inner_residual_async(bad, fields.output(), status, {0, 1}, {}, rule);
    equal(eu::assembly_report(status.check()).reconstruction_fallbacks, 8ULL, "inadmissible traces fall back per point");
}

} // namespace

/// @brief Runs the Euler quadrature suite through the shared test harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    const std::array cases{krona::test::Case{"quadrature", quadrature}};
    return krona::test::run(argc, argv, "transport.euler", cases);
}
