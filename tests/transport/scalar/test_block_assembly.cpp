#include <harness/runner.hpp>
#include <transport/mesh_fixture.hpp>
#include <harness/snapshot.hpp>
#include <krona/linalg/bsr_matrix.hpp>
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/linalg/vector.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {

using namespace krona;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using test::check;
namespace ts = transport::scalar;
namespace td = ts::diffusion;
namespace bc = boundary::scalar;

using test::transport_mesh::Fixture;
using test::transport_mesh::bar;
using test::transport_mesh::skew_grid;

/// @brief Compares a cross-variable diffusion block and its row RHS with independent CSR assembly.
/// @param exec Execution instance shared by both systems.
/// @param f Mesh with at least two boundary patches.
void cross_variable_case(const Exec& exec, const Fixture& f) {
    const auto comm = mpi::CommView::world();
    mesh::device::MeshStorage<Exec> mesh(f.host, {}, exec);
    mesh::device::AuxConnectivityStorage<Exec> conn(f.connectivity, exec);
    td::DiffusionPlan<> plan(mesh.view(), conn.view(), {}, comm, exec, {false, 0});
    linalg::FaceAssemblyPlan<Exec> assembly(f.host, comm, exec);
    boundary::BoundaryLayout<Exec, Real> layout(f.host, mesh.view(), exec);
    bc::Manager<Exec, Real> bc_view(layout);
    bc_view.set(0, bc::FixedValue<Real>{1});
    bc_view.set(1, bc::FixedValue<Real>{2});
    for (std::size_t patch = 2; patch < f.host.patches.size(); ++patch)
        bc_view.set(static_cast<mesh::PatchId>(patch), bc::NormalGradient<Real>{0});
    bc_view.finalize();

    linalg::CsrMatrix<SolverReal, Exec> scalar(assembly.pattern());
    linalg::BsrPattern<Exec> pattern(assembly.pattern(), 4);
    linalg::BsrMatrix<SolverReal, Exec> block(pattern);
    linalg::Vector<SolverReal, Exec> b(scalar.distribution()), bb(block.distribution());
    Kokkos::deep_copy(exec, block.overwrite_blocks(exec), SolverReal{7});
    bb.fill_async(SolverReal{11}, exec);
    const auto ref = transport::assembly::make_system_view(scalar, b, assembly, exec);
    Kokkos::deep_copy(exec, ref.values, SolverReal{7});
    Kokkos::deep_copy(exec, ref.rhs, SolverReal{11});
    const auto cross = transport::assembly::make_system_view(block, bb, assembly, exec, 1, 3);
    const auto full = transport::assembly::make_block_view(block, assembly, exec);
    const auto window = transport::assembly::subblock<2>(full, 2, 1);
    const auto jacobian = transport::assembly::component(window, 1, 1);
    td::DiffusionOperator<> diffusion(plan);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    diffusion.add_system_async(ref, bc_view, status);
    diffusion.add_system_async(cross, bc_view, status);
    diffusion.add_jacobian_async(jacobian, bc_view, status);
    (void)status.check();
    scalar.commit();
    block.commit();
    b.commit();
    bb.commit();
    const auto sv = test::host_snapshot(exec, scalar.read_values(exec));
    const auto bv = test::host_snapshot(exec, block.read_blocks(exec));
    const auto sb = test::host_snapshot(exec, b.read(exec));
    const auto br = test::host_snapshot(exec, bb.read(exec));
    scalar.commit();
    block.commit();
    b.commit();
    bb.commit();
    for (std::size_t k = 0; k < sv.extent(0); ++k)
        for (std::size_t row = 0; row < 4; ++row)
            for (std::size_t col = 0; col < 4; ++col) {
                const bool selected = (row == 1 && col == 3) || (row == 3 && col == 2);
                test::near(bv(k, row, col), selected ? sv(k) : SolverReal{7}, SolverReal{0}, "wrong BSR cross component");
            }
    for (std::size_t i = 0; i < sb.extent(0); ++i)
        for (std::size_t c = 0; c < 4; ++c)
            test::near(br(4*i+c, 0), c == 1 ? sb(i, 0) : SolverReal{11}, SolverReal{0}, "RHS must follow the equation");
}

/// @brief Runs assembly with a Trilinos runtime borrowing the harness runtimes.
/// @param exec Execution instance for assembly and copies.
void run_cross_variable(const Exec& exec) {
    const linalg::Runtime runtime(mpi::CommView::world());
    test::complete(exec, [&] {
        cross_variable_case(exec, bar(mpi::CommView::world()));
        cross_variable_case(exec, skew_grid(mpi::CommView::world()));
    });
}

} // namespace

/// @brief Dispatches the cross-variable assembly case.
/// @param argc Number of command-line arguments.
/// @param argv Test case selection.
/// @return Test harness exit code.
int main(int argc, char** argv) {
    const std::array cases{test::Case{"cross_variable", run_cross_variable}};
    return test::run(argc, argv, "transport.scalar", cases);
}
