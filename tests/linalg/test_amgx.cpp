#include <harness/runner.hpp>

#include <krona/linalg/bsr_matrix.hpp>
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/linalg/solver.hpp>

#include <array>
#include <type_traits>
#include <vector>

namespace {

namespace la = krona::linalg;
namespace mpi = krona::mpi;
using krona::test::Exec;
using GO = la::GlobalOrdinal;

/// @brief Returns a reversed 64-bit global ordinal outside the 32-bit index range.
/// @param row Zero-based logical row index.
/// @return Synthetic global ordinal for `row`.
GO gid(int row) {
    // Reverse the original IDs and put every ID outside the range of a 32-bit index.
    return (GO{1} << 35) - 7 * row;
}

/// @brief Evaluates a manufactured scalar or block coefficient.
/// @param diagonal True for diagonal entries/blocks, false for off-diagonal couplings.
/// @param row Component row index inside the block.
/// @param col Component column index inside the block.
/// @param shift Diagonal shift applied during the collective coefficient refresh pass.
/// @return Matrix coefficient value.
double coefficient(bool diagonal, int row, int col, double shift) {
    if (diagonal) return row == col ? 6.0 + row + shift : 0.05 * (2 * row - col);
    return row == col ? -0.7 : 0.01 * (row + 2 * col);
}

/// @brief Evaluates the manufactured exact solution for a row and component.
/// @param row Zero-based logical row index.
/// @param component Component index within the block.
/// @param factor Global scaling factor applied to the solution.
/// @return Exact solution value.
double exact(int row, int component, double factor) {
    return factor * (0.5 + 0.2 * row + 0.13 * component);
}

/// @brief Checks initial assembly, RHS refresh, and collective coefficient refresh on AmgX.
/// @tparam Width Block width (`1` for CSR, `5` for BSR).
/// @tparam Scalar Scalar type stored by the matrix and vectors.
/// @tparam Matrix Matrix wrapper type (`CsrMatrix` or `BsrMatrix`).
/// @param matrix Matrix under test.
/// @param graph Local CSR input graph used to order coefficients.
/// @param first First global row owned by this rank.
/// @param total Total global row count.
/// @param options Base solver options customized for verified solves.
template<int Width, class Scalar, class Matrix>
void check_solve(Matrix& matrix, const la::CsrInput& graph, int first, int total, la::SolverOptions options) {
    const auto comm = matrix.distribution().communicator();
    la::Vector<Scalar, Exec> exact_solution(matrix.distribution());
    la::Vector<Scalar, Exec> solution(matrix.distribution());
    la::Vector<Scalar, Exec> rhs(matrix.distribution());
    la::Vector<Scalar, Exec> product(matrix.distribution());
    options.verify_residual = true;
    options.maximum_iterations = 90;
    options.restart_length = 12;
    constexpr double tolerance = std::is_same_v<Scalar, float> ? 2.0e-4 : 4.0e-10;

    const auto assign = [](auto& vector, const std::vector<Scalar>& input) {
        auto view = vector.overwrite();
        auto host = Kokkos::create_mirror_view(view);
        for (std::size_t i = 0; i < input.size(); ++i) host(i, 0) = input[i];
        Kokkos::deep_copy(view, host);
        vector.commit();
    };
    const auto snapshot = [](const auto& vector) {
        auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, vector.read());
        vector.commit();
        return result;
    };
    la::Solver solver(matrix, options);

    // On the second pass use a new RHS with the same matrix. On the third pass
    // edit coefficients only on rank zero so the refresh must be collective.
    for (int pass = 0; pass < 3; ++pass) {
        const double factor = pass == 1 ? 2.5 : 1.0;
        const auto rows = solution.local_size() / Width;
        const auto shift = [pass](int row) { return pass == 2 && row < 4 ? 1.5 : 0.0; };
        if (pass == 0 || (pass == 2 && comm.rank() == 0)) {
            std::vector<Scalar> values;
            for (std::size_t row = 0; row < rows; ++row) {
                const int global = first + static_cast<int>(row);
                for (auto entry = graph.row_offsets[row]; entry < graph.row_offsets[row + 1]; ++entry)
                    for (int r = 0; r < Width; ++r)
                        for (int c = 0; c < Width; ++c)
                            values.push_back(static_cast<Scalar>(coefficient(graph.column_gids[entry] == gid(global),
                                                                            r, c, shift(global))));
            }
            matrix.set_values(values);
        }

        std::vector<Scalar> b(solution.local_size()), expected(solution.local_size());
        double local_square = 0;
        for (std::size_t row = 0; row < rows; ++row) {
            const int global = first + static_cast<int>(row);
            for (int r = 0; r < Width; ++r) {
                double value = 0;
                for (int other = std::max(0, global - 1); other <= std::min(total - 1, global + 1); ++other)
                    for (int c = 0; c < Width; ++c)
                        value += coefficient(global == other, r, c, shift(global)) * exact(other, c, factor);
                const auto k = row * Width + static_cast<std::size_t>(r);
                b[k] = static_cast<Scalar>(value);
                expected[k] = static_cast<Scalar>(exact(global, r, factor));
                local_square += static_cast<double>(b[k]) * b[k];
            }
        }
        const auto rhs_norm = std::sqrt(mpi::allreduce<mpi::Reduction::sum>(comm, local_square));
        assign(rhs, b);
        assign(exact_solution, expected);
        if (pass == 0) {
            matrix.apply(exact_solution, product);
            const auto ax = snapshot(product);
            for (std::size_t i = 0; i < b.size(); ++i)
                mpi::require(std::abs(static_cast<double>(ax(i, 0) - b[i])) <= tolerance,
                             "AmgX: matrix product disagrees with manufactured RHS");
        }

        const auto result = pass == 1 ? solver.solve(rhs, solution) : solver.solve_from_zero(rhs, solution, rhs_norm);
        mpi::require(result.iterations_started && result.residual_checked && result.converged &&
                     result.residual_norm <= result.residual_threshold, "AmgX: failed verified solve");
        const auto x = snapshot(solution);
        for (std::size_t i = 0; i < expected.size(); ++i)
            mpi::require(std::abs(static_cast<double>(x(i, 0) - expected[i])) <= tolerance,
                         "AmgX: wrong manufactured solution");

        if constexpr (Width == 5 && std::is_same_v<Scalar, double>) {
            if (pass == 0) {
                // Destroy a second uploaded matrix while the first solver is still live.
                Matrix sibling(matrix.pattern());
                sibling.apply(exact_solution, product);
            }
        }
    }
}

/// @brief Builds a distributed tridiagonal system and executes `check_solve()`.
/// @tparam Width Block width (`1` for CSR, `5` for BSR).
/// @tparam Scalar Scalar type stored by the matrix and vectors.
/// @param comm Communicator shared across all ranks.
/// @param options Solver and preconditioner configuration.
/// @param empty_rank When true on multi-rank runs, leaves ranks beyond rank zero empty.
template<int Width, class Scalar>
void run_system(mpi::CommView comm, const la::SolverOptions& options, bool empty_rank = false) {
    const int first = 4 * comm.rank();
    const int total = 4 * (empty_rank ? 1 : comm.size());
    std::vector<GO> owned;
    la::CsrInput graph;
    graph.row_offsets.push_back(0);
    for (int row = first; row < std::min(first + 4, total); ++row) {
        owned.push_back(gid(row));
        if (row > 0) graph.column_gids.push_back(gid(row - 1));
        if (row + 1 < total) graph.column_gids.push_back(gid(row + 1));
        graph.column_gids.push_back(gid(row));
        graph.row_offsets.push_back(graph.column_gids.size());
    }
    const la::Distribution<Exec> distribution(owned, comm);
    const la::CsrPattern<Exec> pattern(distribution, graph);
    if constexpr (Width == 1) {
        la::CsrMatrix<Scalar, Exec> matrix(pattern);
        check_solve<Width, Scalar>(matrix, graph, first, total, options);
    } else {
        la::BsrMatrix<Scalar, Exec> matrix(pattern, Width);
        check_solve<Width, Scalar>(matrix, graph, first, total, options);
    }
}

/// @brief Exercises AmgX CSR and BSR solves in double and float precision.
void solve(const Exec&) {
    const auto comm = mpi::CommView::world();
    const la::Runtime runtime(comm);
    la::SolverOptions options;
    options.preconditioner = "RELAXATION";
    run_system<1, double>(comm, options);
    run_system<5, double>(comm, options);
    run_system<1, float>(comm, options);
    run_system<5, float>(comm, options);
    if (comm.size() > 1) run_system<5, double>(comm, options, true);

    options.preconditioner = "AMG";
    run_system<5, double>(comm, options);
    options.method = "AMG";
    options.preconditioner = "NONE";
    run_system<5, double>(comm, options);
}

} // namespace

/// @brief Runs the AmgX manufactured-system suite through the shared test harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    constexpr std::array cases{krona::test::Case{"manufactured_systems", solve}};
    return krona::test::run(argc, argv, "linalg.amgx", cases);
}
