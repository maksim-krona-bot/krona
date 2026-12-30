#pragma once

#include <krona/solvers/detail/field_update.hpp>

#include <krona/boundary/scalar/fill.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/solvers/scalar/detail/reconstruction.hpp>
#include <krona/solvers/scalar/detail/solver_declaration.hpp>

namespace krona::solvers::scalar {

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Flux, class Law, class Source, class Inflow, class TimeTerm>
void Solver<Exec, Real, Storage, Layout>::assemble_base_system(const Boundary& boundary, const Flux& flux,
                                                               const Law& law, const Source& source,
                                                               const Inflow& inflow, Real time,
                                                               const TimeTerm& add_time) {
    mpi::require(boundary.execution_space() == exec_, "Scalar solver: boundary uses another execution instance");
    const auto target = transport::assembly::make_system_view(matrix_, rhs_, assembly_, exec_);
    Kokkos::deep_copy(exec_, target.values, SolverReal{0});
    Kokkos::deep_copy(exec_, target.rhs, SolverReal{0});
    status_.begin_async();
    add_time(target);

    // The implicit convection block uses upwind. Higher-order corrections enter the RHS below.
    with_convection([&](const auto& convection) {
        convection.add_system_async(target, boundary, status_, flux, cv::NoReconstruction{},
                                    inflow, time);
    });
    if (diffusion_)
        diffusion_->add_system_async(target, boundary, status_, law, time);
    sources_.add_async(target.rhs, status_, source);

    (void)status_.check();
    if (options_.deferred()) Kokkos::deep_copy(exec_, base_rhs_, target.rhs);
    matrix_.commit();
    rhs_.commit();
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Flux, class Law>
StepResult<Real> Solver<Exec, Real, Storage, Layout>::solve_updates(const Boundary& boundary, const Flux& flux,
                                                                    const Law& law, Real time) {
    StepResult<Real> result{time, {}};
    const auto correction = gr::GradientCorrection{gr::cell_gradients(gradients_)};

    if (!options_.deferred()) {
        result.linear_iterations.push_back(solve_linear_update(Real{1}));
    } else {
        result.linear_iterations.reserve(static_cast<std::size_t>(options_.outer.iterations));
        const auto relaxation = static_cast<Real>(options_.outer.relaxation);
        status_.begin_async();

        const auto run = [&](const auto& add_convection, const auto& prepare_limiters) {
            for (int outer = 0; outer < options_.outer.iterations; ++outer) {
                prepare_iteration(boundary, law, time, prepare_limiters);
                assemble_corrected_rhs(boundary, law, correction, time, add_convection);
                result.linear_iterations.push_back(solve_linear_update(relaxation));
            }
        };
        if (stencil_)
            with_convection_correction(boundary, flux, time, run);
        else
            run([](const auto&) {}, [] {});

        (void)status_.check();
    }
    refresh_fields(boundary, law, time);
    return result;
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Law>
void Solver<Exec, Real, Storage, Layout>::refresh_fields(const Boundary& boundary, const Law& law, Real time) {
    const auto finish = [&](const auto& flux_law) {
        status_.begin_async();
        solvers::detail::update_fields(field_halo_, derivative_halo_, [&] {
            compute_gradient(boundary, flux_law, time);
        }, [&] {
            bc::fill_gradient_async(boundary, field_.component(0), gradients_, status_, flux_law, time);
        });
        (void)status_.check();
    };
    if (diffusion_) finish(law);
    else finish(bc::NoFluxLaw{});
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Law, class Prepare>
void Solver<Exec, Real, Storage, Layout>::prepare_iteration(const Boundary& boundary, const Law& law,
                                                            Real time, const Prepare& prepare) {
    field_halo_.exchange();
    if (diffusion_) compute_gradient(boundary, law, time);
    else compute_gradient(boundary, bc::NoFluxLaw{}, time);
    if (quadratic_) quadratic_->fit_async(exec_, fields::pack(field_));
    if (cell_stencil_ && options_.nonorthogonal_correction)
        bc::fill_component_async(boundary, field_.component(0), status_, law,
                                 gr::GradientCorrection{gr::cell_gradients(gradients_)}, time);
    prepare();
    derivative_halo_.exchange();
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Law>
void Solver<Exec, Real, Storage, Layout>::compute_gradient(const Boundary& boundary, const Law& law, Real time) {
    // Corrected diffusion starts from the previous gradient, or zero on a fresh solver.
    if (options_.nonorthogonal_correction)
        bc::fill_component_async(boundary, field_.component(0), status_, law,
                                 gr::GradientCorrection{gr::cell_gradients(gradients_)}, time);
    else
        bc::fill_component_async(boundary, field_.component(0), status_, law, gr::NoCorrection{}, time);
    gradient_.apply_async(field_, gradients_);
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Law, class Correction, class AddConvection>
void Solver<Exec, Real, Storage, Layout>::assemble_corrected_rhs(const Boundary& boundary, const Law& law,
                                                                 const Correction& correction, Real time,
                                                                 const AddConvection& add_convection) {
    const auto rhs = Kokkos::subview(rhs_.overwrite(exec_), Kokkos::ALL(), 0);
    Kokkos::deep_copy(exec_, rhs, base_rhs_);
    add_convection(rhs);
    if (options_.nonorthogonal_correction)
        diffusion_->add_correction_async(rhs, boundary, status_, law, correction, time);
    rhs_.commit();
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Flux, class Visit>
void Solver<Exec, Real, Storage, Layout>::with_convection_correction(const Boundary& boundary, const Flux& flux,
                                                                     Real time, const Visit& visit) {
    const auto values = fields::pack(field_);
    const auto factors = fields::pack(factors_->view());
    const auto limit = options_.reconstruction.cell_limiter;

    with_convection([&](const auto& convection) {
        const auto with_traces = [&](const auto& inner, const auto& boundary_trace) {
            const auto traces = rec::FaceTraces{inner, boundary_trace, *stencil_};
            const auto reconstruction = cv::make_reconstruction(rec::limited(traces, factors), values);
            const auto checks = [&] {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(convection)>, CentroidConvection>)
                    return rec::FaceChecks{traces};
                else
                    return rec::QuadratureFaceChecks{traces, convection.integration_rule()};
            }();

            visit([&](const auto& rhs) {
                convection.add_correction_async(rhs, boundary, status_, flux, reconstruction, time);
            }, [&] {
                if (limit == rec::CellLimiter::BarthJespersen) {
                    rec::compute_limiters_async<Real>(exec_, values, *cell_stencil_, checks, factors);
                } else if (limit == rec::CellLimiter::Venkatakrishnan) {
                    const auto epsilon = static_cast<Real>(options_.reconstruction.regularization);
                    rec::compute_limiters_async<Real>(exec_, values, *cell_stencil_, checks, factors,
                        rec::Venkatakrishnan{rec::ConstantRegularization<Real>{epsilon}});
                }
            });
        };
        if (quadratic_) {
            const auto trace = rec::Trace{rec::PointSides{}, quadratic_->formula()};
            with_traces(trace, trace);
        } else {
            const auto gradients = rec::gradient_pack(gradients_);
            const auto boundary_trace = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
            detail::with_reconstruction<Real>(options_.reconstruction, gradients,
                [&](auto inner) { with_traces(inner, boundary_trace); });
        }
    });
}

template<class Exec, class Real, class Storage, class Layout>
int Solver<Exec, Real, Storage, Layout>::solve_linear_update(Real relaxation) {
    const auto field = field_.component(0);
    solution_.copy_from_component(field, exec_);
    const auto solved = linear_.solve(rhs_, solution_);
    mpi::require(solved.converged, "Scalar transport: linear solve did not converge");

    if (relaxation == Real{1}) {
        solution_.copy_to_component(field, exec_);
    } else {
        const auto candidate = solution_.read(exec_);
        Kokkos::parallel_for("scalar_solver/relax", Policy(exec_, 0, owned_),
            detail::RelaxSolution<Real, Storage, decltype(field), decltype(candidate)>{field, candidate, relaxation});
        solution_.commit();
    }
    return solved.iterations;
}

} // namespace krona::solvers::scalar