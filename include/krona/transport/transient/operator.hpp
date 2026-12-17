#pragma once

#include <krona/numerics/time/derivative.hpp>
#include <krona/transport/transient/detail/kernels.hpp>
#include <krona/transport/transient/detail/validation.hpp>
#include <krona/transport/transient/status.hpp>

namespace krona::transport::transient {

/// @brief Adds the integrated derivative d(m*q)/dt on owned cells.
/// The multiplier m is held fixed during linearization and may vary across physical time levels.
/// Caller-owned input storage must stay alive and disjoint from written outputs until work completes.
/// @tparam Exec Execution space used by the assembly kernels.
/// @tparam Real Arithmetic type used before converting contributions to destination storage.
/// @tparam Components Number of components advanced together.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal, int Components = 1>
class TransientOperator {
    static_assert(std::is_floating_point_v<Real> && Components > 0);
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>; ///< Owned-cell iteration policy.
    using Flags = typename AssemblyStatus<Exec>::flags_type;                  ///< Writable diagnostics passed to kernels.

public:
    using execution_space = Exec;                     ///< Execution space used for submissions.
    using memory_space = typename Exec::memory_space; ///< Memory space accessible to the operator.

    /// @brief Binds the owned-cell count and the execution instance.
    /// @param owned Number of owned entries in the cell-to-diagonal map.
    /// @param exec Execution instance shared with the diagnostic batch.
    explicit TransientOperator(std::size_t owned, Exec exec = {}) : owned_(owned), exec_(exec) {
        execution::require_kokkos();
    }

    /// @brief Adds a caller-supplied local coefficient times identity to each owned diagonal block.
    /// The device-callable provider returns the positive coefficient for a cell, e.g. V/dtau.
    /// The target carries writable scalar entries or BSR blocks and their diagonal entry map.
    /// @tparam Target Scalar or block matrix view with an owned-cell diagonal map.
    /// @tparam Status Standalone transient status or combined scalar assembly status.
    /// @tparam Coefficient Device-callable provider returning one positive coefficient per owned cell.
    /// @param target Initialized matrix coefficients to increment.
    /// @param status Open diagnostic batch on the operator's execution instance.
    /// @param coefficient Provider for the integrated diagonal contribution.
    template<class Target, class Status, class Coefficient>
    void add_jacobian_async(Target target, Status& status, Coefficient coefficient) const {
        mpi::guarded([&] {
            launch_jacobian(target, device_flags(status), coefficient);
        });
    }

    /// @brief Adds only the physical-time diagonal w[0]*m; no state, history or RHS is needed.
    /// @tparam Target Scalar or block matrix view with an owned-cell diagonal map.
    /// @tparam Status Standalone transient status or combined scalar assembly status.
    /// @tparam Weight Floating-point type of the derivative weights.
    /// @tparam N Number of accepted levels in the derivative formula.
    /// @tparam Mass Device-callable provider of the multiplier at the new time.
    /// @param target Initialized matrix coefficients to increment.
    /// @param status Open diagnostic batch on the operator's execution instance.
    /// @param derivative Time derivative weights. Only the leading weight is used.
    /// @param mass Cell multiplier at the new time level.
    template<class Target, class Status, class Weight, std::size_t N, class Mass>
    void add_jacobian_async(Target target, Status& status, numerics::time::Derivative<Weight, N> derivative,
                            Mass mass) const {
        mpi::guarded([&] {
            const Real weight = checked_weight(derivative.weights[0], true);
            detail::validate_mass<Exec>(mass, owned_);
            const auto flags = device_flags(status);
            launch_jacobian(target, flags, detail::PhysicalDiagonal<Real, Mass, Flags>{weight, mass, flags});
        });
    }

    /// @brief Adds w[0]*m to the matrix and the known accepted terms to a separate RHS view or pack.
    /// @tparam Target Scalar or block matrix view with an owned-cell diagonal map.
    /// @tparam Rhs Writable scalar view, field view or component pack for the owned RHS.
    /// @tparam Status Standalone transient status or combined scalar assembly status.
    /// @tparam Weight Floating-point type of the derivative weights.
    /// @tparam N Number of accepted levels in the derivative formula.
    /// @tparam Mass Device-callable provider of the multiplier at the new time.
    /// @tparam History Accepted states and their multipliers in descending time order.
    /// @param target Initialized matrix coefficients to increment.
    /// @param rhs Initialized right-hand side to increment, with one entry per owned cell and component.
    /// @param status Open diagnostic batch on the operator's execution instance.
    /// @param derivative Weights including inverse physical time, starting with the new-time weight.
    /// @param mass Cell multiplier at the new time level.
    /// @param history Accepted levels supplying the known time terms.
    template<class Target, class Rhs, class Status, class Weight, std::size_t N, class Mass, class History>
    void add_system_async(Target target, Rhs rhs, Status& status,
                          numerics::time::Derivative<Weight, N> derivative, Mass mass, History history) const {
        mpi::guarded([&] {
            auto output = fields::pack(rhs);
            auto weights = validate(derivative, mass, history, output);
            detail::validate_matrix<Exec, Components>(target, owned_);
            mpi::require(output.size() == owned_, "Transient: incompatible RHS size");
            auto values = detail::matrix_values(target);
            auto entries = target.entries.diagonal;
            const auto flags = device_flags(status);
            Kokkos::parallel_for("transient/add_system", Policy(exec_, 0, owned_),
                detail::AddRows<Real, decltype(values), decltype(entries), decltype(output), decltype(weights),
                                Mass, History, Flags>{values, entries, output, weights, mass, history, flags});
        });
    }

    /// @brief Convenience overload for scalar assembly slices carrying their RHS.
    /// @tparam Target Scalar system view with matrix coefficients, RHS and a diagonal map.
    /// @tparam Status Standalone transient status or combined scalar assembly status.
    /// @tparam Weight Floating-point type of the derivative weights.
    /// @tparam N Number of accepted levels in the derivative formula.
    /// @tparam Mass Device-callable provider of the multiplier at the new time.
    /// @tparam History Accepted states and their multipliers in descending time order.
    /// @param target Initialized coefficients and RHS to increment.
    /// @param status Open diagnostic batch on the operator's execution instance.
    /// @param derivative Weights including inverse physical time, starting with the new-time weight.
    /// @param mass Cell multiplier at the new time level.
    /// @param history Accepted levels supplying the known time terms.
    template<class Target, class Status, class Weight, std::size_t N, class Mass, class History>
    void add_system_async(Target target, Status& status, numerics::time::Derivative<Weight, N> derivative,
                          Mass mass, History history) const {
        add_system_async(target, target.rhs, status, derivative, mass, history);
    }

    /// @brief Adds the negative integrated derivative to an existing residual r = b - A*q.
    /// @tparam Field Readable scalar view, field view or pack of candidate values.
    /// @tparam Output Writable scalar view, field view or pack of residual values.
    /// @tparam Status Standalone transient status or combined scalar assembly status.
    /// @tparam Weight Floating-point type of the derivative weights.
    /// @tparam N Number of accepted levels in the derivative formula.
    /// @tparam Mass Device-callable provider of the multiplier at the new time.
    /// @tparam History Accepted states and their multipliers in descending time order.
    /// @param field Candidate at the new time level.
    /// @param output Initialized residual to increment. Keep it disjoint from the candidate and history.
    /// @param status Open diagnostic batch on the operator's execution instance.
    /// @param derivative Weights including inverse physical time, starting with the new-time weight.
    /// @param mass Cell multiplier paired with the candidate.
    /// @param history Accepted levels used in the derivative.
    template<class Field, class Output, class Status, class Weight, std::size_t N, class Mass, class History>
    void add_residual_async(Field field, Output output, Status& status,
                            numerics::time::Derivative<Weight, N> derivative, Mass mass, History history) const {
        mpi::guarded([&] {
            auto input = fields::pack(field).as_const();
            auto residual = fields::pack(output);
            auto weights = validate(derivative, mass, history, residual);
            transport::detail::validate_pack<Exec, Components, false>(input, owned_);
            if (owned_ != 0) transport::detail::reject_exact_alias(input, residual);
            const auto flags = device_flags(status);
            Kokkos::parallel_for("transient/add_residual", Policy(exec_, 0, owned_),
                detail::ResidualRows<Real, decltype(input), decltype(residual), decltype(weights), Mass, History,
                                     Flags>{input, residual, weights, mass, history, flags});
        });
    }

    /// @brief Returns the number of owned cells processed by the operator.
    [[nodiscard]] std::size_t local_size() const noexcept { return owned_; }
    /// @brief Returns the execution instance used to submit the kernels.
    [[nodiscard]] const Exec& execution_space_instance() const noexcept { return exec_; }

private:
    std::size_t owned_; ///< Number of owned cells and diagonal map entries.
    Exec exec_;         ///< Execution instance shared with the diagnostic batch.

    /// @brief Validates the matrix descriptor and queues the diagonal-only kernel.
    /// @tparam Target Scalar or block matrix view with an owned-cell diagonal map.
    /// @tparam Coefficient Device-callable provider of the diagonal contribution.
    /// @param target Initialized matrix coefficients to increment.
    /// @param flags Writable diagnostics for the open batch.
    /// @param coefficient Provider evaluated once per owned cell.
    template<class Target, class Coefficient>
    void launch_jacobian(Target target, Flags flags, Coefficient coefficient) const {
        detail::validate_matrix<Exec, Components>(target, owned_);
        auto values = detail::matrix_values(target);
        auto entries = target.entries.diagonal;
        Kokkos::parallel_for("transient/add_jacobian", Policy(exec_, 0, owned_),
            detail::AddJacobianRows<Real, Components, decltype(values), decltype(entries), Coefficient,
                                    Flags>{values, entries, coefficient, flags});
    }

    /// @brief Borrows diagnostics from an open batch with the common temporal slot layout.
    /// @tparam Status Standalone transient status or a combined scalar status.
    /// @param status Diagnostic batch on this operator's execution instance.
    /// @return Device view sharing the batch diagnostics.
    template<class Status>
    [[nodiscard]] Flags device_flags(const Status& status) const {
        static_assert(std::is_same_v<typename Status::temporal_diagnostics, detail::Diagnostic>,
                      "Transient: status must reserve the temporal diagnostic slots");
        return status.device_flags(exec_);
    }

    /// @brief Converts a derivative weight to the operator's computation precision.
    /// @tparam Weight Floating-point type of the input weight.
    /// @param input Weight supplied by the temporal scheme.
    /// @param current Whether this is the new-time weight, which must be positive.
    /// @return Finite weight in computation precision.
    template<class Weight>
    static Real checked_weight(Weight input, bool current) {
        const Real weight = static_cast<Real>(input);
        mpi::require(std::isfinite(weight) && (!current || weight > Real{0}),
                     "Transient: invalid derivative coefficients in computation precision");
        return weight;
    }

    /// @brief Checks the history and the writable component layout for a time-term assembly.
    /// @tparam Weight Floating-point type of the derivative weights.
    /// @tparam N Number of accepted levels in the derivative formula.
    /// @tparam Mass Device-callable provider of the new-time multiplier.
    /// @tparam History Accepted states and their multipliers in descending time order.
    /// @tparam Output Writable component pack of RHS or residual values.
    /// @param derivative Weights including inverse physical time.
    /// @param mass Cell multiplier at the new time level.
    /// @param history Accepted inputs, which must be disjoint from the output.
    /// @param output Destination read and updated by the kernel.
    /// @return Validated derivative weights converted to computation precision.
    template<class Weight, std::size_t N, class Mass, class History, class Output>
    auto validate(numerics::time::Derivative<Weight, N> derivative,
                  const Mass& mass, const History& history, const Output& output) const {
        static_assert(N == History::size, "Time derivative requires exactly one input layer per history coefficient");
        Kokkos::Array<Real, N + 1> weights;
        for (std::size_t j = 0; j <= N; ++j)
            weights[j] = checked_weight(derivative.weights[j], j == 0);
        detail::validate_mass<Exec>(mass, owned_);
        transport::detail::validate_pack<Exec, Components, true>(output, owned_);
        detail::validate_history<Exec, Components>(history, output, owned_);
        return weights;
    }
};

} // namespace krona::transport::transient
