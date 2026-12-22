#pragma once

#include <krona/linalg/amgx/detail/system.hpp>
#include <krona/linalg/amgx/vector.hpp>
#include <krona/linalg/solve_result.hpp>
#include <krona/mpi/collectives.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>
#include <utility>

namespace krona::linalg::amgx {

/// @brief Reduction functor accumulating `||rhs - product||_2^2` in `double` precision.
/// @tparam Scalar Stored vector precision (`float` or `double`).
template<class Scalar>
struct ResidualNormSquared {
    const Scalar* rhs;     ///< Device pointer to right-hand side entries.
    const Scalar* product; ///< Optional device pointer to `A * x` entries (treated as zero when null).

    /// @brief Adds the squared residual of entry `i` into `sum`.
    /// @param i Local scalar entry index.
    /// @param sum Running sum of squared residuals.
    KOKKOS_INLINE_FUNCTION
    void operator()(std::size_t i, double& sum) const {
        const double value = static_cast<double>(rhs[i]) - (product ? static_cast<double>(product[i]) : 0.0);
        sum += value * value;
    }
};

} // namespace krona::linalg::amgx

namespace krona::linalg {

/// @brief Solves an assembled CSR or BSR system on AmgX at its coefficient precision.
/// @tparam Matrix KRONA AmgX `CsrMatrix` or `BsrMatrix` type (`float` -> `dFFI`, `double` -> `dDDI`).
/// @details `matrix` must outlive this solver. Solves are collective and blocking across all ranks
///          (including ranks with zero owned rows). Calls must not run concurrently on one instance.
template<class Matrix>
class Solver {
public:
    using Scalar = typename Matrix::scalar_type;     ///< Coefficient and solve precision.
    using Exec = typename Matrix::execution_space;   ///< Kokkos execution space used for norms and zero-fills.

    /// @brief Validates `options`, builds the AmgX config string, and borrows `matrix`.
    /// @param matrix Matrix supplying graph, coefficients, and distribution (must outlive this solver).
    /// @param options Method, preconditioner, side, and stopping controls (identical on all ranks).
    explicit Solver(const Matrix& matrix, SolverOptions options = {})
        : matrix_(matrix), options_(std::move(options)),
          relative_tolerance_(options_.relative_tolerance.value_or(std::is_same_v<Scalar, float> ? 1.0e-5 : 1.0e-10)),
          configuration_(mpi::guarded([&] {
              mpi::require(std::isfinite(relative_tolerance_) && relative_tolerance_ >= 0 && relative_tolerance_ < 1 &&
                           std::isfinite(options_.absolute_tolerance) && options_.absolute_tolerance >= 0 &&
                           (relative_tolerance_ > 0 || options_.absolute_tolerance > 0) &&
                           options_.maximum_iterations >= 0 && options_.restart_length > 0,
                           "Linalg: invalid solver stopping parameters");
              return amgx::solver_configuration(options_);
          })) {}

    /// @brief Collectively uploads changed coefficients and refreshes the AmgX solver setup if needed.
    void prepare() {
        mpi::guarded([&] { prepare_system(matrix_.sync()); });
    }

    /// @brief Solves `A * x = rhs` in place, starting from the current values in `solution`.
    /// @param rhs Committed right-hand side sharing the matrix distribution.
    /// @param solution Committed initial guess on entry; updated iterate on return.
    /// @return Status flags, max rank iteration count, and residual metrics.
    [[nodiscard]] SolveResult solve(const Vector<Scalar, Exec>& rhs, Vector<Scalar, Exec>& solution) {
        return solve_impl(rhs, solution, std::nullopt, Exec{});
    }

    /// @brief Clears `solution` on `exec` and solves `A * x = rhs` from a zero initial guess.
    /// @param rhs Committed right-hand side sharing the matrix distribution.
    /// @param solution Committed solution vector (cleared even on early exit).
    /// @param rhs_norm Global Euclidean norm of `rhs`, identical on every rank.
    /// @param exec Execution instance used to clear `solution` and compute residuals.
    /// @return Status flags, max rank iteration count, and residual metrics.
    [[nodiscard]] SolveResult solve_from_zero(const Vector<Scalar, Exec>& rhs, Vector<Scalar, Exec>& solution,
                                              double rhs_norm, const Exec& exec = {}) {
        return solve_impl(rhs, solution, rhs_norm, exec);
    }

private:
    /// @brief Lazily creates the native solver and re-runs `AMGX_solver_setup` when coefficients changed.
    /// @param system Synchronized AmgX system owning the uploaded matrix.
    void prepare_system(amgx::System& system) {
        if (!solver_) solver_ = std::make_unique<amgx::NativeSolver>(system, configuration_);
        if (setup_generation_ != matrix_.generation_) {
            solver_->prepare();
            setup_generation_ = matrix_.generation_;
        }
    }

    /// @brief Computes the global L2 norm `||rhs - product||_2` (or `||rhs||_2` when `product` is null).
    /// @param rhs Right-hand side vector.
    /// @param product Optional `A * x` vector.
    /// @param exec Execution instance running the local reduction.
    /// @return Global Euclidean norm across all ranks.
    double norm(const Vector<Scalar, Exec>& rhs, const Vector<Scalar, Exec>* product, const Exec& exec) const {
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        double sum = 0;
        Kokkos::parallel_reduce("linalg/residual_norm", Policy(exec, 0, rhs.local_size()),
            amgx::ResidualNormSquared<Scalar>{rhs.data(), product ? product->data() : nullptr}, sum);
        return std::sqrt(mpi::allreduce<mpi::Reduction::sum>(matrix_.distribution().communicator(), sum));
    }

    /// @brief Computes the true residual norm `||rhs - A * solution||_2` using the uploaded AmgX system.
    /// @param system Synchronized AmgX system.
    /// @param rhs Right-hand side vector.
    /// @param solution Current iterate vector.
    /// @param exec Execution instance running the local norm reduction.
    /// @return Global true residual L2 norm.
    double residual(amgx::System& system, const Vector<Scalar, Exec>& rhs,
                    const Vector<Scalar, Exec>& solution, const Exec& exec) {
        if (!product_) product_ = std::make_unique<Vector<Scalar, Exec>>(matrix_.distribution());
        if (system.active()) system.multiply(solution.data(), product_->data());
        return norm(rhs, product_.get(), exec);
    }

    /// @brief Shared collective solve path for arbitrary or zero initial guesses.
    /// @param rhs Committed right-hand side vector.
    /// @param solution Committed solution vector (must not alias `rhs`).
    /// @param zero_guess_rhs_norm Supplied `||rhs||_2` for zero-guess solves, or `std::nullopt`.
    /// @param exec Execution instance used for clearing `solution` and norm reductions.
    /// @return Solve outcome and residual metrics.
    [[nodiscard]] SolveResult solve_impl(const Vector<Scalar, Exec>& rhs, Vector<Scalar, Exec>& solution,
                                         std::optional<double> zero_guess_rhs_norm, const Exec& exec) {
        matrix_.check_vectors(rhs, solution);
        return mpi::guarded([&] {
            SolveResult result;
            result.rhs_norm = zero_guess_rhs_norm ? *zero_guess_rhs_norm : norm(rhs, nullptr, exec);
            mpi::require(std::isfinite(result.rhs_norm) && result.rhs_norm >= 0, "Linalg: invalid RHS norm");
            if (matrix_.distribution().global_size() == 0) {
                mpi::require(result.rhs_norm == 0, "Linalg: nonzero RHS norm for an empty system");
                result.converged = result.residual_checked = true;
                result.residual_norm = result.relative_residual = 0;
                result.residual_threshold = options_.absolute_tolerance;
                return result;
            }

            amgx::System* system = nullptr;
            if (zero_guess_rhs_norm) {
                // AmgX's zero-guess entry point does not initialize x for every solver.
                solution.fill(Scalar{0}, exec);
                result.initial_residual_norm = result.rhs_norm;
            } else {
                system = &matrix_.sync();
                result.initial_residual_norm = residual(*system, rhs, solution, exec);
            }
            mpi::require(std::isfinite(result.initial_residual_norm), "Linalg: nonfinite initial residual");
            const double reference = result.rhs_norm > 0 ? result.rhs_norm : result.initial_residual_norm;
            result.residual_threshold = std::max(options_.absolute_tolerance, relative_tolerance_ * reference);
            mpi::require(std::isfinite(result.residual_threshold), "Linalg: stopping threshold overflow");

            const auto record_residual = [&](double value) {
                result.residual_checked = true;
                result.residual_norm = value;
                result.relative_residual = reference > 0 ? value / reference :
                    (value == 0 ? 0 : std::numeric_limits<double>::infinity());
                result.converged = std::isfinite(value) && value <= result.residual_threshold;
            };

            if (result.initial_residual_norm <= result.residual_threshold || options_.maximum_iterations == 0) {
                record_residual(result.initial_residual_norm);
                return result;
            }

            if (!system) system = &matrix_.sync();
            prepare_system(*system);
            const auto native = solver_->solve(rhs.data(), solution.data(), result.residual_threshold,
                                               zero_guess_rhs_norm.has_value());
            const auto comm = matrix_.distribution().communicator();
            result.iterations_started = true;
            const std::array local{native.iterations, static_cast<int>(!native.converged)};
            std::array<int, local.size()> reduced{};
            mpi::allreduce<mpi::Reduction::max>(comm, std::span{local}, std::span{reduced});
            result.iterations = reduced[0];
            result.krylov_converged = reduced[1] == 0;
            if (options_.verify_residual) record_residual(residual(*system, rhs, solution, exec));
            else result.converged = result.krylov_converged;
            return result;
        });
    }

    const Matrix& matrix_;                       ///< Borrowed AmgX matrix wrapper (must outlive this solver).
    SolverOptions options_;                      ///< Method, preconditioner, side, and stopping controls.
    double relative_tolerance_;                  ///< Effective relative tolerance after precision default.
    std::string configuration_;                  ///< Prebuilt AmgX `config_version=2,...` configuration string.
    std::unique_ptr<amgx::NativeSolver> solver_; ///< Lazily created native AmgX solver handle.
    std::unique_ptr<Vector<Scalar, Exec>> product_; ///< Lazy scratch vector holding `A * x` for residual checks.
    std::uint64_t setup_generation_ = 0;         ///< `matrix_.generation_` value last passed to `AMGX_solver_setup`.
};

} // namespace krona::linalg