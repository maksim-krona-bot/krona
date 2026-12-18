namespace krona::solvers::flow {

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Output, class Rule>
void Solver<Exec, Real, Properties, EOS, Storage>::add_inner_residual(Output output, const Rule& rule) {
    const auto& values = field_;
    const auto submit = [&](const auto& traces) {
        euler_.add_inner_residual_async(eu::Reconstruction{traces, values}, output, status_, {}, {}, rule);
    };
    if (!options_.reconstruction.reconstructs()) {
        if (gradient_halo_) gradient_halo_->exchange();
        const auto trace = rec::Trace{rec::CellSides{}, rec::FirstOrder{}};
        submit(rec::FaceTraces{trace, trace, stencil_});
        return;
    }

    const auto assemble = [&](const auto& inner, const auto& boundary_trace) {
        const auto traces = rec::FaceTraces{inner, boundary_trace, stencil_};
        if (factors_) {
            const auto factors = fields::pack(factors_->view());
            if constexpr (std::is_same_v<Rule, eu::CentroidIntegration>) {
                rec::compute_limiters_async<Real>(exec_, values, cell_stencil_, rec::FaceChecks{traces}, factors);
            } else {
                rec::compute_limiters_async<Real>(exec_, values, cell_stencil_,
                                                  rec::QuadratureFaceChecks{traces, rule}, factors);
            }
            gradient_halo_->exchange();
            submit(rec::limited(traces, factors));
        } else {
            gradient_halo_->exchange();
            submit(traces);
        }
    };

    if (quadratic_) {
        const auto trace = rec::Trace{rec::PointSides{}, quadratic_->formula()};
        assemble(trace, trace);
    } else {
        detail::with_gradient_traces<Real>(options_.reconstruction, rec::gradient_pack(*gradients_), assemble);
    }
}

// The residual and boundary Jacobian use the same owner trace on physical faces.
template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_boundary_reconstruction(const Visit& visit) const {
    const auto& values = field_;
    const auto with_trace = [&](const auto& trace) {
        const auto traces = rec::FaceTraces{trace, trace, stencil_};
        if constexpr (!std::is_same_v<decltype(trace.formula), rec::FirstOrder>) {
            if (factors_)
                return visit(eu::Reconstruction{rec::limited(traces, fields::pack(factors_->view())), values});
        }
        return visit(eu::Reconstruction{traces, values});
    };
    if (!options_.reconstruction.reconstructs())
        return with_trace(rec::Trace{rec::CellSides{}, rec::FirstOrder{}});
    if (quadratic_)
        return with_trace(rec::Trace{rec::PointSides{}, quadratic_->formula()});
    detail::with_gradient_traces<Real>(options_.reconstruction, rec::gradient_pack(*gradients_),
        [&](const auto&, const auto& boundary_trace) { with_trace(boundary_trace); });
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class Output, class Rule>
void Solver<Exec, Real, Properties, EOS, Storage>::add_euler_residual(const Boundary& boundary, Output output,
                                                                      const Rule& rule, Real time) {
    add_inner_residual(output, rule);
    with_boundary_reconstruction([&](const auto& reconstruction) {
        euler_.add_boundary_residual_async(reconstruction, output, boundary, status_,
                                           eu::EvaluatedExterior<>{}, time, {}, rule);
    });
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::assemble_residual(const Boundary& boundary, 
                                                                     IterationResult& result, 
                                                                     detail::IterationTimer& timer, const StepContext& step) {
    mpi::require(boundary.execution_space() == exec_, "Flow: boundary uses another execution instance");

    field_halo_.exchange();
    if (gradient_)
        detail::prepare_gradients(boundary, detail::primitive_views(field_), *gradient_, field_,
                                  *gradients_, properties_, options_.viscous_enabled, *boundary_status_, step.time);
    else if (factors_) {
        // The limiter uses the physical-face samples even when the quadratic fit uses only cell values.
        boundary_status_->begin_async();
        boundary.apply_async(detail::primitive_views(field_), *boundary_status_, boundary::scalar::NoFluxLaw{},
                             ph::Corrections<>{}, step.time);
        boundary_status_->check();
    }
    if (quadratic_) quadratic_->fit_async(exec_, field_);
    if (timer.active() && (gradient_ || quadratic_)) exec_.fence("Flow: field preparation complete");
    result.timings.prepare_fields = timer.lap();

    residual_.fill_async(exec_, AccumulationReal{0});
    const auto output = fields::pack(residual_.view());
    status_.begin_async();
    if (quadrature_)
        add_euler_residual(boundary, output, *quadrature_, step.time);
    else
        add_euler_residual(boundary, output, eu::CentroidIntegration{}, step.time);

    if (viscous_) {
        viscous_status_->begin_async();
        viscous_->add_residual_async(field_, *gradients_, output, boundary,
                                     *viscous_status_, step.time);
    }
    std::visit([&](const auto& derivative) {
        using Derivative = std::remove_cvref_t<decltype(derivative)>;
        if constexpr (!std::is_same_v<Derivative, std::monostate>) {
            const auto mass = tt::CellMass{mesh_.geometry.cell_volume};
            temporal_status_.begin_async();
            temporal_.add_residual_async(conserved_, output, temporal_status_, derivative, mass,
                history_->template history<Derivative::history_size>(mass));
        }
    }, step.derivative);
    const auto squares = detail::pack_residual(exec_, euler_.plan().communicator(), output, rhs_);
    double total_square = 0;
    for (std::size_t c = 0; c < squares.size(); ++c) {
        result.equation_residual_norms[c] = std::sqrt(squares[c]);
        total_square += squares[c];
    }
    result.residual_norm = std::sqrt(total_square);
    mpi::require(std::isfinite(result.residual_norm), "Flow: nonfinite residual norm");
    result.timings.residual = timer.lap();
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::assemble_jacobian(const Boundary& boundary, const StepContext& step) {
    const auto target = transport::make_block_assembly_view(matrix_, assembly_, exec_);
    Kokkos::deep_copy(exec_, target.blocks, SolverReal{0});

    // The compact implicit stencil uses cell-centred values on inner faces.
    const auto& values = field_;
    euler_.add_inner_jacobian_async(target, values, status_, eu::FrozenRusanov{eos_});
    with_boundary_reconstruction([&](const auto& reconstruction) {
        euler_.add_boundary_jacobian_async(target, reconstruction, boundary, status_, eu::EvaluatedExterior<>{},
                                           step.time, {}, eu::WallLinearization{eu::RusanovWallPressure{}});
    });

    const auto primitive = detail::primitive_views(field_);
    const auto cfl = static_cast<Real>(options_.pseudo_time.cfl);
    const auto weight = std::visit([](const auto& derivative) -> TemporalReal {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(derivative)>, std::monostate>)
            return TemporalReal{0};
        else return derivative.weights[0];
    }, step.derivative);
    if (viscous_) {
        viscous_->add_jacobian_async(values, *gradients_, target, boundary, *viscous_status_, step.time);
        const detail::DiffusiveScale scale{properties_, static_cast<Real>(eos_.cv()),
                                           static_cast<Real>(options_.bulk_viscosity)};
        temporal_.add_jacobian_async(target, temporal_status_,
            detail::PseudoTimeDiagonal{mesh_, connectivity_, primitive, eos_, cfl, weight, scale});
    } else {
        temporal_.add_jacobian_async(target, temporal_status_,
            detail::PseudoTimeDiagonal{mesh_, connectivity_, primitive, eos_, cfl, weight, detail::InviscidScale{}});
    }
}

} // namespace krona::solvers::flow
