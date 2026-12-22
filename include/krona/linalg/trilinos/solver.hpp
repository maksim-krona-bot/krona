#pragma once

#include <krona/linalg/trilinos/preconditioner.hpp>
#include <krona/linalg/solve_result.hpp>
#include <krona/linalg/solver_options.hpp>
#include <krona/linalg/trilinos/solver_parameters.hpp>

#include <BelosTpetraAdapter.hpp>
#include <BelosSolverFactory_Tpetra.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

namespace krona::linalg {

/// @brief Connects a KRONA matrix and vectors to a Belos linear problem and Krylov solver.
/// @tparam Matrix KRONA CSR or BSR matrix type. Its scalar type is the precision Belos uses.
/// @tparam PrecScalar Precision of the native preconditioner, which can differ from the solver's.
/// @details Owns the Belos problem, solver manager, and preconditioner. The borrowed matrix must outlive it.
/// Solves are collective and blocking, and calls on this object must run one at a time.
template<class Matrix, class PrecScalar = PreconditionerReal>
class Solver {
    using Scalar = typename Matrix::scalar_type;
    using Exec = typename Matrix::execution_space;
    using T = Types<Scalar, Exec>;
    using MV = typename T::multivector_type;
    using OP = typename T::operator_type;
    using Problem = Belos::LinearProblem<Scalar, MV, OP>;
public:
    using scalar_type = Scalar;
    using preconditioner_scalar_type = PrecScalar;
    using preconditioner_type = Preconditioner<Matrix, PrecScalar>;
    using manager_type = Belos::SolverManager<Scalar, MV, OP>;

    /// @brief Constructs the solver for a reusable matrix.
    /// @param matrix Borrowed matrix with the graph and coefficient storage for each solve.
    /// @param options Method, preconditioner name and stopping policy.
    /// @param backend_parameters Optional native Belos and preconditioner parameters.
    /// @param custom_factory Optional factory overriding the named preconditioner.
    explicit Solver(const Matrix& matrix, SolverOptions options = {},
                    trilinos::SolverParameters backend_parameters = {},
                    typename preconditioner_type::Factory custom_factory = {})
        : matrix_(matrix), options_(std::move(options)), solver_parameters_(std::move(backend_parameters.solver)),
          preconditioner_(matrix,
              make_preconditioner_options(options_, std::move(backend_parameters.preconditioner)),
              std::move(custom_factory)) {
        mpi::guarded([&] {
            relative_tolerance_ = options_.relative_tolerance.value_or(std::is_same_v<Scalar, float> ? 1.0e-5 : 1.0e-10);
            mpi::require(std::isfinite(relative_tolerance_) && relative_tolerance_ >= 0 && relative_tolerance_ < 1 &&
                std::isfinite(options_.absolute_tolerance) && options_.absolute_tolerance >= 0 &&
                (relative_tolerance_ > 0 || options_.absolute_tolerance > 0) &&
                options_.maximum_iterations >= 0,
                "Linalg: invalid solver tolerances or iteration limits");
            auto parameters = Teuchos::rcp(new Teuchos::ParameterList(solver_parameters_));
            Belos::SolverFactory<Scalar, MV, OP> factory;
            method_ = detail::upper_name(options_.method);
            if (method_ == "FGMRES") method_ = "FLEXIBLE GMRES";
            manager_ = factory.create(method_, parameters);
            const auto valid = manager_->getValidParameters();
            mpi::require(valid->isParameter("Convergence Tolerance") && valid->isParameter("Maximum Iterations"),
                         "Linalg: selected Belos manager does not expose the common stopping controls");
            mpi::require(!valid->isParameter("Num Blocks") || solver_parameters_.isParameter("Num Blocks") ||
                         options_.restart_length > 0, "Linalg: nonpositive Krylov restart length");
            // Keep one problem and manager so later solves can bind new vectors to the same operator.
            problem_ = Teuchos::rcp(new Problem);
            problem_->setOperator(matrix_.native());
            const bool symmetric = method_.ends_with("CG") || method_ == "MINRES";
            problem_->setHermitian(symmetric);
            side_ = options_.side == PreconditioningSide::Automatic ?
                (symmetric ? PreconditioningSide::Left : PreconditioningSide::Right) : options_.side;
            mpi::require(!preconditioner_.enabled() || method_ != "BICGSTAB" || side_ == PreconditioningSide::Right,
                         "Linalg: Belos BICGSTAB requires right preconditioning");
            mpi::require(!preconditioner_.enabled() || method_ != "FLEXIBLE GMRES" || side_ == PreconditioningSide::Right,
                         "Linalg: flexible GMRES requires right preconditioning");
            manager_->setProblem(problem_);
        });
    }
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    /// @brief Prepares and installs the preconditioner before a solve.
    /// Optional. solve() also prepares it when iterations are needed.
    void prepare() {
        mpi::guarded([&] {
            // Let a rebuild release the old hierarchy before allocating a new one.
            problem_->setLeftPrec(Teuchos::null);
            problem_->setRightPrec(Teuchos::null);
            preconditioner_.prepare();
            if (side_ == PreconditioningSide::Left) problem_->setLeftPrec(preconditioner_.native());
            else problem_->setRightPrec(preconditioner_.native());
        });
    }

    /// @brief Returns a mutable reference to the owned preconditioner wrapper.
    /// @return Reference to `preconditioner_`.
    [[nodiscard]] preconditioner_type& preconditioner() noexcept { return preconditioner_; }
    /// @brief Returns a read-only reference to the owned preconditioner wrapper.
    /// @return Const reference to `preconditioner_`.
    [[nodiscard]] const preconditioner_type& preconditioner() const noexcept { return preconditioner_; }
    /// @brief Returns the underlying Belos solver manager handle.
    /// @return Const reference to the retained `RCP`.
    [[nodiscard]] const Teuchos::RCP<manager_type>& native() const noexcept { return manager_; }

    /// @brief Solves `A * x = rhs` in place, starting from the supplied values in `solution`.
    /// @details Relative tolerance scales by `||rhs||_2` when nonzero, or by `||rhs - A*x_0||_2` otherwise.
    /// @param rhs Right-hand side vector sharing the matrix distribution.
    /// @param solution Initial guess on entry; updated iterate on return.
    /// @return Status flags, iteration count, and residual metrics.
    [[nodiscard]] SolveResult solve(const Vector<Scalar, Exec>& rhs, Vector<Scalar, Exec>& solution) {
        return solve_impl(rhs, solution, std::nullopt, Exec{});
    }

    /// @brief Clears `solution` and solves `A * x = rhs` from a zero initial guess.
    /// @details Uses `rhs` directly as the initial residual, skipping the initial `A*x` and norm reduction.
    /// @param rhs Right-hand side vector sharing the matrix distribution.
    /// @param solution Cleared on `exec`, then overwritten with the resulting iterate (even on early exit).
    /// @param rhs_norm Global Euclidean norm of `rhs`, identical on every rank.
    /// @param exec Execution instance used to clear `solution`.
    /// @return Status flags, iteration count, and residual metrics.
    [[nodiscard]] SolveResult solve_from_zero(const Vector<Scalar, Exec>& rhs, Vector<Scalar, Exec>& solution,
                                              double rhs_norm, const Exec& exec = {}) {
        return solve_impl(rhs, solution, rhs_norm, exec);
    }

private:
    /// @brief Shared collective solve path for arbitrary or zero initial guesses.
    /// @param rhs Committed right-hand side vector.
    /// @param solution Committed solution vector (must not alias `rhs`).
    /// @param zero_guess_rhs_norm Supplied `||rhs||_2` for zero-guess solves, or `std::nullopt`.
    /// @param exec Execution instance used to clear `solution` when starting from zero.
    /// @return Solve outcome and residual metrics.
    [[nodiscard]] SolveResult solve_impl(const Vector<Scalar, Exec>& rhs, Vector<Scalar, Exec>& solution,
                                         std::optional<double> zero_guess_rhs_norm, const Exec& exec) {
        matrix_.require_committed();
        rhs.require_committed();
        solution.require_committed();
        const auto* map = matrix_.distribution().native().getRawPtr();
        mpi::require(rhs.distribution().native().getRawPtr() == map && solution.distribution().native().getRawPtr() == map,
                     "Linalg: solve vectors must share the matrix distribution");
        mpi::require(rhs.native().getRawPtr() != solution.native().getRawPtr(), "Linalg: RHS and solution alias");
        return mpi::guarded([&] {
            SolveResult result;
            result.rhs_norm = zero_guess_rhs_norm ? *zero_guess_rhs_norm : static_cast<double>(rhs.native()->norm2());
            mpi::require(std::isfinite(result.rhs_norm), "Linalg: nonfinite RHS norm");
            mpi::require(result.rhs_norm >= 0, "Linalg: negative RHS norm");
            if (zero_guess_rhs_norm) solution.fill(Scalar{0}, exec);
            if (matrix_.distribution().global_size() == 0) {
                mpi::require(result.rhs_norm == 0, "Linalg: nonzero RHS norm for an empty system");
                result.converged = true;
                result.residual_checked = true;
                result.residual_norm = result.relative_residual = 0;
                result.residual_threshold = options_.absolute_tolerance;
                return result;
            }
            const auto residual_buffer = [&]() -> auto& {
                if (residual_.is_null())
                    residual_ = Teuchos::rcp(new typename T::vector_type(matrix_.distribution().native(), false));
                return *residual_;
            };
            const auto residual_norm = [&] {
                auto& residual = residual_buffer();
                matrix_.native()->apply(*solution.native(), residual);
                residual.update(Scalar{1}, *rhs.native(), Scalar{-1});
                return static_cast<double>(residual.norm2());
            };
            result.initial_residual_norm = zero_guess_rhs_norm ? result.rhs_norm : residual_norm();
            mpi::require(std::isfinite(result.initial_residual_norm), "Linalg: nonfinite initial residual");
            const double reference = result.rhs_norm > 0 ? result.rhs_norm : result.initial_residual_norm;
            result.residual_threshold = std::max(options_.absolute_tolerance, relative_tolerance_*reference);
            mpi::require(std::isfinite(result.residual_threshold), "Linalg: stopping threshold overflow");
            const auto record_residual = [&](double norm) {
                result.residual_checked = true;
                result.residual_norm = norm;
                result.relative_residual = reference > 0 ? norm/reference :
                    (norm == 0 ? 0 : std::numeric_limits<double>::infinity());
                result.converged = std::isfinite(norm) && norm <= result.residual_threshold;
            };
            if (result.initial_residual_norm <= result.residual_threshold || options_.maximum_iterations == 0) {
                record_residual(result.initial_residual_norm);
                return result;
            }

            prepare();
            problem_->setLHS(solution.native());
            problem_->setRHS(rhs.native());
            // Belos managers may take a non-const view of this buffer.
            if (zero_guess_rhs_norm) residual_buffer().assign(*rhs.native());
            problem_->setInitResVec(residual_);
            mpi::require(problem_->setProblem(), "Linalg: Belos rejected the linear problem");
            auto parameters = Teuchos::rcp(new Teuchos::ParameterList(*manager_->getCurrentParameters()));
            const auto valid = manager_->getValidParameters();
            // Express the wrapper's absolute stopping threshold in the form this manager accepts.
            // Managers with configurable scaling use the raw norm. The others use the initial norm.
            const bool unscaled = valid->isParameter("Implicit Residual Scaling") || valid->isParameter("Residual Scaling");
            const double tolerance = unscaled ? result.residual_threshold :
                result.residual_threshold/result.initial_residual_norm;
            const Scalar native_tolerance = static_cast<Scalar>(tolerance);
            mpi::require(std::isfinite(native_tolerance) && native_tolerance > Scalar{0},
                         "Linalg: stopping tolerance cannot be represented by the solver scalar");
            parameters->set("Convergence Tolerance", native_tolerance);
            parameters->set("Maximum Iterations", options_.maximum_iterations);
            if (valid->isParameter("Implicit Residual Scaling")) parameters->set("Implicit Residual Scaling", "None");
            // CG/BICGSTAB give the legacy name priority when both names occur.
            if (valid->isParameter("Residual Scaling")) parameters->set("Residual Scaling", "None");
            if (valid->isParameter("Explicit Residual Scaling")) parameters->set("Explicit Residual Scaling", "None");
            if (options_.trilinos.orthogonalization && !solver_parameters_.isParameter("Orthogonalization")) {
                mpi::require(!options_.trilinos.orthogonalization->empty(),
                             "Linalg: Trilinos orthogonalization must be nonempty");
                if (valid->isParameter("Orthogonalization"))
                    parameters->set("Orthogonalization", *options_.trilinos.orthogonalization);
            }
            if (valid->isParameter("Num Blocks") && !solver_parameters_.isParameter("Num Blocks"))
                parameters->set("Num Blocks", options_.restart_length);
            // Allow enough restart cycles to reach the common iteration limit.
            if (valid->isParameter("Maximum Restarts") && valid->isParameter("Num Blocks") &&
                !solver_parameters_.isParameter("Maximum Restarts")) {
                const int length = parameters->get<int>("Num Blocks");
                mpi::require(length > 0, "Linalg: nonpositive Krylov restart length");
                parameters->set("Maximum Restarts", options_.maximum_iterations/length +
                    static_cast<int>(options_.maximum_iterations%length != 0));
            }
            manager_->setParameters(parameters);
            result.iterations_started = true;
            result.krylov_converged = manager_->solve() == Belos::Converged;
            result.iterations = manager_->getNumIters();
            // An independent check costs another matrix apply and a global norm reduction.
            if (options_.verify_residual) record_residual(residual_norm());
            else result.converged = result.krylov_converged;
            Kokkos::fence("Linalg: solve complete");
            return result;
        });
    }

    /// @brief Merges `SolverOptions::trilinos` preconditioner fields into native parameters without overriding explicit entries.
    /// @param options Solver options supplying the preconditioner name and optional Trilinos overrides.
    /// @param parameters Caller-supplied native parameter list (takes precedence on conflicting keys).
    /// @return `PreconditionerOptions` ready to construct `preconditioner_`.
    static PreconditionerOptions make_preconditioner_options(const SolverOptions& options,
                                                             Teuchos::ParameterList parameters) {
        const auto& tr = options.trilinos;
        mpi::require(tr.preconditioner_update_every >= 1,
                     "Linalg: preconditioner_update_every must be at least 1");
        if (tr.orthogonalization)
            mpi::require(!tr.orthogonalization->empty(), "Linalg: Trilinos orthogonalization must be nonempty");
        if (tr.relaxation_type)
            mpi::require(!tr.relaxation_type->empty(), "Linalg: Trilinos relaxation_type must be nonempty");
        if (tr.relaxation_sweeps)
            mpi::require(*tr.relaxation_sweeps >= 1, "Linalg: Trilinos relaxation_sweeps must be at least 1");
        if (tr.relaxation_damping)
            mpi::require(std::isfinite(*tr.relaxation_damping) && *tr.relaxation_damping > 0,
                         "Linalg: Trilinos relaxation_damping must be finite and positive");
        if (tr.rbiluk_level_of_fill)
            mpi::require(*tr.rbiluk_level_of_fill >= 0, "Linalg: Trilinos rbiluk_level_of_fill must be nonnegative");

        const auto type = detail::upper_name(options.preconditioner);
        if (type == "RELAXATION") {
            if (tr.relaxation_type && !parameters.isParameter("relaxation: type"))
                parameters.set("relaxation: type", *tr.relaxation_type);
            if (tr.relaxation_sweeps && !parameters.isParameter("relaxation: sweeps"))
                parameters.set("relaxation: sweeps", *tr.relaxation_sweeps);
            if (tr.relaxation_damping && !parameters.isParameter("relaxation: damping factor"))
                parameters.set("relaxation: damping factor", *tr.relaxation_damping);
        } else if (type == "SCHWARZ" && tr.rbiluk_level_of_fill) {
            auto& inner = parameters.sublist("inner preconditioner parameters");
            if (!inner.isParameter("fact: iluk level-of-fill"))
                inner.set("fact: iluk level-of-fill", *tr.rbiluk_level_of_fill);
        } else if (type == "RBILUK" && tr.rbiluk_level_of_fill && !parameters.isParameter("fact: iluk level-of-fill")) {
            parameters.set("fact: iluk level-of-fill", *tr.rbiluk_level_of_fill);
        }
        return PreconditionerOptions{options.preconditioner, std::move(parameters), tr.preconditioner_update_every};
    }

    const Matrix& matrix_;                  ///< Borrowed matrix object (must outlive this solver).
    SolverOptions options_;                 ///< Backend-independent stopping and method options.
    Teuchos::ParameterList solver_parameters_; ///< Caller-supplied native Belos parameters.
    preconditioner_type preconditioner_;    ///< Owned preconditioner wrapper.
    Teuchos::RCP<Problem> problem_;         ///< Reusable Belos linear problem.
    Teuchos::RCP<manager_type> manager_;    ///< Native Belos solver manager.
    Teuchos::RCP<typename T::vector_type> residual_; ///< Lazy reusable residual buffer for `b - A*x`.
    std::string method_;                    ///< Uppercase normalized Belos method name.
    PreconditioningSide side_ = PreconditioningSide::Right; ///< Resolved left/right preconditioning side.
    double relative_tolerance_ = 0;         ///< Effective relative tolerance after precision default.
};

} // namespace krona::linalg