namespace krona::solvers::flow {

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
IterationResult Solver<Exec, Real, Properties, EOS, Storage>::iterate(const Boundary& boundary) {
    mpi::require(!history_, "Flow: iterate requires steady options");
    const StepContext step;
    detail::IterationTimer timer{options_.measure_iteration_time};
    IterationResult iteration;
    assemble_residual(boundary, iteration, timer, step);
    finish_iteration(boundary, iteration, timer, true, step);
    return iteration;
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
        detail::IterationTimer timer{options_.measure_iteration_time};
        IterationResult iteration;
        assemble_residual(boundary, iteration, timer, step);
        result.final_residual = iteration.residual_norm;
        if (result.updates == 0) result.initial_residual = result.final_residual;
        const double tolerance = std::max(control.absolute_tolerance, control.relative_tolerance * result.initial_residual);
        result.converged = result.final_residual <= tolerance;
        const bool update = !result.converged && result.updates < control.maximum_iterations;
        finish_iteration(boundary, iteration, timer, update, step);
        observe(result.updates, iteration);
        if (!update) return result;
        ++result.updates;
    }
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::finish_iteration(const Boundary& boundary, 
                                                                    IterationResult& result, 
                                                                    detail::IterationTimer& timer, 
                                                                    bool update, const StepContext& step) {
    if (update) {
        if (!temporal_status_.pending()) temporal_status_.begin_async();
        assemble_jacobian(boundary, step);
    }
    if (temporal_status_.pending()) temporal_status_.check();
    result.euler = status_.check();
    if (viscous_status_) viscous_status_->check();
    if (update) {
        matrix_.commit();
        result.timings.jacobian = timer.lap();
        solve_linear_update(result, timer);
    }
    result.timings.total = timer.total();
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
void Solver<Exec, Real, Properties, EOS, Storage>::solve_linear_update(IterationResult& result, 
                                                                       detail::IterationTimer& timer) {
    const auto solved = linear_.solve_from_zero(rhs_, increment_, result.residual_norm, exec_);
    mpi::require(solved.converged, "Flow: linear solve did not converge");
    result.linear_iterations = solved.iterations;
    if (solved.residual_checked) result.linear_residual_norm = solved.residual_norm;
    result.timings.linear_solve = timer.lap();
    detail::update_state<Real, Storage>(exec_, conserved_, increment_.read(exec_),
        detail::primitive_views(field_), eos_, static_cast<Real>(options_.pseudo_time.relaxation));
    increment_.commit();
    result.timings.update_state = timer.lap();
}

} // namespace krona::solvers::flow