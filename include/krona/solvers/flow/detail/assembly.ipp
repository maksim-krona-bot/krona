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
        const auto gradients = rec::gradient_pack(*gradients_);
        const auto boundary_trace = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
        detail::with_gradient_trace<Real>(options_.reconstruction, gradients,
            [&](const auto& inner) { assemble(inner, boundary_trace); });
    }
}

// The residual and boundary Jacobian share the same limited interior reconstruction.
template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_boundary_reconstruction(const Visit& visit) const {
    const auto& values = field_;
    if (!options_.reconstruction.reconstructs()) {
        const auto trace = rec::Trace{rec::CellSides{}, rec::FirstOrder{}};
        return visit(eu::Reconstruction{rec::FaceTraces{trace, trace, stencil_}, values});
    }

    const auto with_trace = [&](const auto& trace) {
        const auto traces = rec::FaceTraces{trace, trace, stencil_};
        if (factors_)
            return visit(eu::Reconstruction{rec::limited(traces, fields::pack(factors_->view())), values});
        return visit(eu::Reconstruction{traces, values});
    };
    if (quadratic_)
        return with_trace(rec::Trace{rec::PointSides{}, quadratic_->formula()});
    with_trace(rec::Trace{rec::PointSides{}, rec::Linear{rec::gradient_pack(*gradients_)}});
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class Output, class Rule>
void Solver<Exec, Real, Properties, EOS, Storage>::add_euler_residual(const Boundary& boundary, Output output,
                                                                      const Rule& rule) {
    add_inner_residual(output, rule);
    with_boundary_reconstruction([&](const auto& reconstruction) {
        euler_.add_boundary_residual_async(reconstruction, output, boundary, status_,
                                           eu::EvaluatedExterior<>{}, Real{0}, {}, rule);
    });
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::assemble_residual(const Boundary& boundary, 
                                                                     IterationResult& result, 
                                                                     detail::IterationTimer& timer) {
    mpi::require(boundary.execution_space() == exec_, "Steady flow: boundary uses another execution instance");

    field_halo_.exchange();
    if (gradient_)
        detail::prepare_gradients(boundary, detail::primitive_views(field_), *gradient_, field_,
                                  *gradients_, properties_, options_.viscous_enabled, *boundary_status_);
    else if (factors_) {
        // The limiter uses the physical-face samples even when the quadratic fit uses only cell values.
        boundary_status_->begin_async();
        boundary.apply_async(detail::primitive_views(field_), *boundary_status_);
        boundary_status_->check();
    }
    if (quadratic_) quadratic_->fit_async(exec_, field_);
    if (timer.active() && (gradient_ || quadratic_)) exec_.fence("Flow: field preparation complete");
    result.timings.prepare_fields = timer.lap();

    residual_.fill_async(exec_, AccumulationReal{0});
    const auto output = fields::pack(residual_.view());
    status_.begin_async();
    if (quadrature_)
        add_euler_residual(boundary, output, *quadrature_);
    else
        add_euler_residual(boundary, output, eu::CentroidIntegration{});

    if (viscous_) {
        viscous_status_->begin_async();
        viscous_->add_residual_async(field_, *gradients_, output, boundary,
                                     *viscous_status_);
    }
    const auto squares = detail::pack_residual(exec_, euler_.plan().communicator(), output, rhs_);
    double total_square = 0;
    for (std::size_t c = 0; c < squares.size(); ++c) {
        result.equation_residual_norms[c] = std::sqrt(squares[c]);
        total_square += squares[c];
    }
    result.residual_norm = std::sqrt(total_square);
    mpi::require(std::isfinite(result.residual_norm), "Steady flow: nonfinite spatial residual norm");
    result.timings.residual = timer.lap();
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::assemble_jacobian(const Boundary& boundary) {
    const auto target = transport::make_block_assembly_view(matrix_, assembly_, exec_);
    Kokkos::deep_copy(exec_, target.blocks, SolverReal{0});

    // The compact implicit stencil uses cell-centred values on inner faces.
    const auto& values = field_;
    euler_.add_inner_jacobian_async(target, values, status_, eu::FrozenRusanov{eos_});
    with_boundary_reconstruction([&](const auto& reconstruction) {
        euler_.add_boundary_jacobian_async(target, reconstruction, boundary, status_, eu::EvaluatedExterior<>{});
    });

    const auto primitive = detail::primitive_views(field_);
    const auto cfl = static_cast<Real>(options_.pseudo_time.cfl);
    if (viscous_) {
        viscous_->add_jacobian_async(values, *gradients_, target, boundary, *viscous_status_);
        const detail::DiffusiveScale scale{properties_, static_cast<Real>(eos_.cv()),
                                           static_cast<Real>(options_.bulk_viscosity)};
        detail::add_pseudo_time_diagonal(exec_, mesh_, connectivity_, target, primitive, eos_, cfl, scale);
    } else {
        detail::add_pseudo_time_diagonal(exec_, mesh_, connectivity_, target, primitive, eos_, cfl);
    }
}

} // namespace krona::solvers::flow
