#pragma once

#include <krona/solvers/compressible/detail/assembly.hpp>
#include <krona/solvers/compressible/detail/prepare_fields.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace krona::solvers::compressible {

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
IterationResult Solver<Exec, Real, Properties, EOS, Storage>::iterate(const Boundary& boundary) {
    mpi::require(!history_, "Flow: iterate requires steady options");
    const auto result = evaluate_iteration(boundary, StepContext{}, [](double) { return true; });
    prepare_cell_fields(boundary, Real{0});
    derivative_halo_.exchange();
    finish_boundary(boundary, Real{0});
    return result;
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class Observe>
SolveResult Solver<Exec, Real, Properties, EOS, Storage>::solve_steady(const Boundary& boundary,
                                                                       const Observe& observe) {
    mpi::require(!history_, "Flow: solve_steady requires steady options");
    return solve_iterations(boundary, observe, {});
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
void Solver<Exec, Real, Properties, EOS, Storage>::initialize_history(double initial_time) {
    mpi::require(history_ && history_->size() == 0, "Flow: expected uninitialized transient history");
    mpi::require(std::isfinite(initial_time) && std::abs(initial_time) <= std::numeric_limits<Real>::max(),
                 "Flow: initial physical time is unrepresentable");
    history_->accept_step_async(conserved_);
    exec_.fence("Flow: initial history ready");
    initial_time_ = time_ = initial_time;
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class Observe>
StepResult Solver<Exec, Real, Properties, EOS, Storage>::advance(const Boundary& boundary, const Observe& observe) {
    mpi::require(history_ && history_->size() != 0, "Flow: initialize transient history before advancing");
    mpi::require(steps_ < std::numeric_limits<std::uint64_t>::max(), "Flow: physical step index overflow");
    const auto& options = *options_.time;
    const double next = initial_time_ + static_cast<double>(steps_ + 1) * options.dt;
    mpi::require(std::isfinite(next) && next > time_ && std::abs(next) <= std::numeric_limits<Real>::max(),
                 "Flow: physical time cannot advance");
    const auto t = static_cast<Real>(next);
    mpi::require(t > static_cast<Real>(time_), "Flow: new boundary time is indistinguishable in computation precision");

    StepContext step;
    step.time = t;
    const bool bdf2 = options.scheme == ct::TimeScheme::Bdf2 && history_->size() == 2;
    const auto dt = static_cast<TemporalReal>(options.dt);
    if (bdf2) step.derivative = nt::Bdf2{}.coefficients(dt);
    else step.derivative = nt::BackwardEuler{}.coefficients(dt);
    const auto result = solve_iterations(boundary, observe, step);

    history_->accept_step_async(conserved_);
    exec_.fence("Flow: accepted history ready");
    ++steps_;
    time_ = next;
    return {time_, bdf2 ? ct::TimeScheme::Bdf2 : ct::TimeScheme::BackwardEuler, result};
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class Observe>
SolveResult Solver<Exec, Real, Properties, EOS, Storage>::solve_iterations(const Boundary& boundary,
                                                                           const Observe& observe,
                                                                           const StepContext& step) {
    const auto& control = options_.pseudo_time;
    SolveResult result;
    while (true) {
        const auto iteration = evaluate_iteration(boundary, step, [&](double residual_norm) {
            result.final_residual = residual_norm;
            if (result.updates == 0) result.initial_residual = residual_norm;
            const double tolerance = std::max(control.absolute_tolerance,
                                              control.relative_tolerance * result.initial_residual);
            result.converged = residual_norm <= tolerance;
            return !result.converged && result.updates < control.maximum_iterations;
        });
        if (!iteration.linear_iterations) finish_boundary(boundary, step.time);
        observe(result.updates, iteration);
        if (!iteration.linear_iterations) return result;
        ++result.updates;
    }
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class DecideUpdate>
IterationResult Solver<Exec, Real, Properties, EOS, Storage>::evaluate_iteration(const Boundary& boundary, 
                                                                                 const StepContext& step, 
                                                                                 const DecideUpdate& decide_update) {
    diagnostics::IterationTimer timer{options_.measure_iteration_time};
    IterationResult result;
    prepare_cell_fields(boundary, step.time);

    const auto evaluate = [&](const auto& rule) {
        with_face_reconstruction(rule, [&](const auto& reconstruction) {
            if (timer.active()) exec_.fence("Flow: field preparation complete");
            result.timings.prepare_fields = timer.lap();

            assemble_residual(boundary, reconstruction, rule, step, result);
            result.timings.residual = timer.lap();
            const bool update = decide_update(result.residual_norm);
            if (update) assemble_jacobian(boundary, reconstruction, step);
            result.euler = eu::assembly_report(status_.check());
            if (update) {
                matrix_.commit();
                result.timings.jacobian = timer.lap();
                solve_linear_update(result, timer);
            }
        });
    };
    if (quadrature_) evaluate(*quadrature_);
    else evaluate(eu::CentroidIntegration{});

    result.timings.total = timer.total();
    return result;
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
void Solver<Exec, Real, Properties, EOS, Storage>::solve_linear_update(IterationResult& result,
                                                                       diagnostics::IterationTimer& timer) {
    const auto solved = linear_.solve_from_zero(rhs_, increment_, result.residual_norm, exec_);
    mpi::require(solved.converged, "Flow: linear solve did not converge");
    result.linear_iterations = solved.iterations;
    if (solved.residual_checked) result.linear_residual_norm = solved.residual_norm;
    result.timings.linear_solve = timer.lap();
    detail::update_state<Real, Storage>(exec_, conserved_, increment_.read(exec_),
        krona::flow::detail::primitive_views(field_), eos_, static_cast<Real>(options_.pseudo_time.relaxation));
    increment_.commit();
    result.timings.update_state = timer.lap();
}

} // namespace krona::solvers::compressible
