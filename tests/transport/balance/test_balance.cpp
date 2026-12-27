#include <harness/runner.hpp>
#include <transport/mesh_fixture.hpp>
#include <harness/snapshot.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/transport/assembly/slices.hpp>
#include <krona/transport/balance/flux_jacobian.hpp>
#include <krona/transport/balance/source.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace balance_tests {

using namespace krona;
using Exec = execution::ExecutionSpace;
using Space = Exec::memory_space;
using Real = ComputeReal;
using test::check;
namespace ta = transport::assembly;
namespace bal = transport::balance;

using test::transport_mesh::Fixture;
using test::transport_mesh::bar;
using test::transport_mesh::skew_grid;

using Map = Kokkos::View<std::size_t*, Space>;
using Blocks = Kokkos::View<Real***, Kokkos::LayoutRight, Space>;
using Face = bal::FaceJacobian<Real, 1, 2>;

/// @brief Dense reference graph, including columns for remote cells.
struct Entries {
    Map diagonal;          ///< Owned-cell diagonal entries.
    Map owner_entries;     ///< Off-diagonals for all inner faces.
    Map neighbour_entries; ///< Opposite entries for internal faces.
};

/// @brief Builds a dense entry map independently from the production sparse graph.
/// @param exec Execution instance for the deep copies.
/// @param m Analytic mesh with grouped faces.
/// @return Entry indices for a row-major array of blocks.
Entries dense_entries(const Exec& exec, const mesh::host::MeshPart& m) {
    Entries e{Map("diag", m.n_own), Map("owner", m.n_inner_faces), Map("neighbour", m.n_internal_faces)};
    auto d = Kokkos::create_mirror_view(e.diagonal);
    auto a = Kokkos::create_mirror_view(e.owner_entries);
    auto b = Kokkos::create_mirror_view(e.neighbour_entries);
    const auto width = static_cast<std::size_t>(m.n_cells);
    for (std::size_t i = 0; i < d.extent(0); ++i) d(i) = i * width + i;
    for (std::size_t f = 0; f < a.extent(0); ++f) {
        const auto owner = static_cast<std::size_t>(m.face_owner[f]);
        const auto neighbour = static_cast<std::size_t>(m.face_neigh[f]);
        a(f) = owner * width + neighbour;
        if (f < b.extent(0)) b(f) = neighbour * width + owner;
    }
    Kokkos::deep_copy(exec, e.diagonal, d);
    Kokkos::deep_copy(exec, e.owner_entries, a);
    Kokkos::deep_copy(exec, e.neighbour_entries, b);
    exec.fence();
    return e;
}

/// @brief Derivative of the exchange law S = (2(y-x), 2(x-y)).
struct ExchangeJacobian {
    Real rate = 2; ///< Exchange coefficient.

    /// @brief Returns the constant local exchange derivative for any owned cell.
    /// @return Two-by-two matrix of source density derivatives.
    KOKKOS_INLINE_FUNCTION math::StaticMatrix<Real, 2> operator()(std::size_t) const {
        return {{-rate, rate, rate, -rate}};
    }
};

/// @brief Evaluates the exchange at x = 3 and y = 1.
struct Exchange {
    /// @brief Evaluates both densities from the same local law.
    /// @param cell Owned cell index.
    /// @return Opposite contributions to the two equations.
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const {
        const math::StaticMatrix<Real, 2, 1> state{{3, 1}};
        return (ExchangeJacobian{}(cell) * state).values;
    }
};

/// @brief Checks both signs, volume factors, strided RHS and untouched matrix coefficients.
/// @param exec Shared execution instance.
/// @param rate Coefficient to use in the derivative, optionally nonfinite.
void exchange(const Exec& exec, Real rate = 2) {
    auto f = bar(mpi::CommView::world());
    auto& m = f.host;
    const auto n = static_cast<std::size_t>(m.n_own);
    for (std::size_t i = 0; i < n; ++i) m.cell_volume[i] = static_cast<GeometryReal>(i + 2);
    mesh::device::MeshStorage<Exec> mesh(m, {}, exec);
    const auto entries = dense_entries(exec, m);
    Blocks blocks("blocks", n * n, 6, 6);
    Kokkos::View<Real**, Kokkos::LayoutRight, Space> rhs("rhs", n * 6, 2);
    Kokkos::deep_copy(exec, blocks, Real{7});
    Kokkos::deep_copy(exec, rhs, Real{11});
    const auto target = ta::subblock<2>(ta::BlockView{blocks, entries}, 1, 3);
    const auto output = ta::rhs_pack<2>(Kokkos::subview(rhs, Kokkos::ALL(), 1), 6, 1);
    bal::SourceOperator<> sources(mesh.view(), exec);
    bal::AssemblyStatus<> status(exec);
    status.begin_async();
    sources.add_components_async(output, status, Exchange{});
    sources.add_jacobian_async(target, status, ExchangeJacobian{rate});
    (void)status.check();

    const auto a = test::host_snapshot(exec, blocks);
    const auto b = test::host_snapshot(exec, rhs);
    for (std::size_t i = 0; i < n; ++i) {
        const Real volume = static_cast<Real>(i + 2);
        for (std::size_t row = 0; row < 6; ++row) {
            const Real s = row == 1 ? -4 : row == 2 ? 4 : 0;
            check(b(6*i + row, 0) == 11 && b(6*i + row, 1) == 11 + volume*s, "exchange RHS");
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t col = 0; col < 6; ++col) {
                    Real expected = 7;
                    if (i == j && row >= 1 && row <= 2 && col >= 3 && col <= 4)
                        expected += volume * (row + 2 == col ? 2 : -2);
                    check(a(i*n + j, row, col) == expected, "exchange Jacobian");
                }
        }
    }
}

enum class Fault { None, Short, BadEntry };

/// @brief Compares row gather with a face-by-face scatter on a dense host matrix.
/// @param exec Shared execution instance.
/// @param f Independent analytic mesh.
/// @param fault Optional invalid provider or graph entry.
void flux(const Exec& exec, const Fixture& f, Fault fault = Fault::None) {
    const auto& m = f.host;
    mesh::device::MeshStorage<Exec> mesh(m, {}, exec);
    mesh::device::AuxConnectivityStorage<Exec> conn(f.connectivity, exec);
    const auto entries = dense_entries(exec, m);
    const auto width = static_cast<std::size_t>(m.n_cells);
    const auto count = static_cast<std::size_t>(m.n_own) * width;
    Blocks blocks("blocks", count, 6, 6);
    Kokkos::deep_copy(exec, blocks, Real{7});
    if (fault == Fault::BadEntry) Kokkos::deep_copy(exec, entries.owner_entries, count);
    const auto faces = static_cast<std::size_t>(m.n_faces);
    Kokkos::View<Face*, Space> jac("derivatives", faces - (fault == Fault::Short));
    Kokkos::deep_copy(exec, jac, Face{{{2, 3}}, {{-5, 4}}});
    const auto target = ta::subblock<1, 2>(ta::BlockView{blocks, entries}, 3, 1);
    bal::AssemblyStatus<> status(exec);
    status.begin_async();
    bal::add_flux_jacobian_async(mesh.view(), conn.view(), target, status, jac);
    (void)status.check();

    const auto a = test::host_snapshot(exec, blocks);
    std::vector<std::array<Real, 2>> expected(count);
    for (std::size_t i = 0; i < faces; ++i) {
        const auto p = static_cast<std::size_t>(m.face_owner[i]);
        expected[p*width + p][0] += 2;
        expected[p*width + p][1] += 3;
        if (m.face_neigh[i] < 0) continue;
        const auto q = static_cast<std::size_t>(m.face_neigh[i]);
        expected[p*width + q][0] -= 5;
        expected[p*width + q][1] += 4;
        if (m.face_neigh[i] >= m.n_own) continue;
        expected[q*width + p][0] -= 2;
        expected[q*width + p][1] -= 3;
        expected[q*width + q][0] += 5;
        expected[q*width + q][1] -= 4;
    }
    for (std::size_t k = 0; k < count; ++k)
        for (std::size_t row = 0; row < 6; ++row)
            for (std::size_t col = 0; col < 6; ++col) {
                Real value = 7;
                if (row == 3 && (col == 1 || col == 2)) value += expected[k][col-1];
                check(a(k, row, col) == value, "flux Jacobian differs from face scatter");
            }
}

} // namespace balance_tests

/// @brief Runs one source, flux or validation test.
/// @param argc,argv Harness arguments.
/// @return Test harness exit code.
int main(int argc, char** argv) {
    using namespace balance_tests;
    const std::array cases{
        test::Case{"exchange", [](const Exec& e) { exchange(e); }},
        test::Case{"flux", [](const Exec& e) { flux(e, skew_grid(mpi::CommView::world())); }},
        test::Case{"duplicate", [](const Exec& e) { flux(e, bar(mpi::CommView::world(), true)); }},
        test::Case{"empty", [](const Exec& e) { flux(e, bar(mpi::CommView::world(), false, false, true)); }},
        test::Case{"distributed", [](const Exec& e) {
            const auto comm = mpi::CommView::world();
            flux(e, bar(comm, true));
            flux(e, bar(comm, false, true));
            flux(e, skew_grid(comm));
        }},
        test::Case{"subblock", [](const Exec&) {
            (void)ta::subblock<2>(ta::BlockView{Blocks("small", 1, 3, 3), Entries{}}, 2, 0);
        }},
        test::Case{"rhs_range", [](const Exec&) {
            (void)ta::rhs_pack<2>(Kokkos::View<Real*, Space>("rhs", 8), 4, 3);
        }},
        test::Case{"source_nan", [](const Exec& e) { exchange(e, std::numeric_limits<Real>::quiet_NaN()); }},
        test::Case{"flux_short", [](const Exec& e) { flux(e, bar(mpi::CommView::world()), Fault::Short); }},
        test::Case{"bad_entry", [](const Exec& e) { flux(e, bar(mpi::CommView::world()), Fault::BadEntry); }}};
    return test::run(argc, argv, "transport.balance", cases);
}
