#pragma once

#include <krona/solvers/detail/residual.hpp>
#include <krona/solvers/scalar/detail/solve_step.hpp>

namespace krona::solvers::scalar {

template<class Exec, class Real, class Storage, class Layout>
template<class Target, class Boundary, class Flux, class Law, class Inflow>
void Solver<Exec, Real, Storage, Layout>::assemble_transport(const Target& target, const Boundary& boundary, 
                                                             const Flux& flux, const Law& law,
                                                             const Inflow& inflow, Real time) {
    const auto field = field_.component(0);
    // The source may read gradients even when every face uses first-order upwind.
    if (stencil_) {
        with_convection_correction(boundary, flux, time, [&](const auto& add_correction, const auto& prepare) {
            prepare_iteration(boundary, law, time, prepare);
            add_correction(target.rhs);
        });
    } else {
        prepare_iteration(boundary, law, time, [] {});
    }
    if (history_) add_time_term<true>(target);
    with_convection([&](const auto& convection) {
        convection.add_residual_async(field, target.rhs, boundary, status_, flux,
                                      cv::NoReconstruction{}, inflow, time);
        convection.add_jacobian_async(target, boundary, status_, flux, time);
    });
    if (diffusion_) {
        if (options_.nonorthogonal_correction) {
            const auto correction = gr::GradientCorrection{gr::cell_gradients(gradients_)};
            diffusion_->add_residual_async(field, target.rhs, boundary, status_, law, correction, time);
        } else {
            diffusion_->add_residual_async(field, target.rhs, boundary, status_, law, time);
        }
        diffusion_->add_jacobian_async(target, boundary, status_, law, time);
    }
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Flux, class Law, class Source, class Constraint, class Inflow>
IterationResult<Real> Solver<Exec, Real, Storage, Layout>::iterate(const Boundary& boundary, const Flux& flux, 
                                                                   const Law& law, const Source& source,
                                                                   const Constraint& constrain, const Inflow& inflow, Real time) {
    mpi::require(boundary.execution_space() == exec_, "Scalar solver: boundary uses another execution instance");
    const auto target = transport::assembly::make_system_view(matrix_, rhs_, assembly_, exec_);
    const auto field = field_.component(0);
    Kokkos::deep_copy(exec_, target.values, SolverReal{0});
    Kokkos::deep_copy(exec_, target.rhs, SolverReal{0});
    status_.begin_async();

    assemble_transport(target, boundary, flux, law, inflow, time);
    sources_.add_linearized_async(target, status_, source);
    (void)status_.check();

    // At zero increment the right-hand side is the full nonlinear residual.
    const auto norm = solvers::detail::global_l2(exec_, comm_, target.rhs, owned_, "scalar_solver/residual");
    matrix_.commit();
    rhs_.commit();
    const auto solved = linear_.solve_from_zero(rhs_, solution_, norm, exec_);
    mpi::require(solved.converged, "Scalar solver: linear increment solve did not converge");

    status_.begin_async();
    const auto flags = status_.template device_flags<ts::DiagnosticGroup>(exec_);
    const auto delta = Kokkos::subview(solution_.read(exec_), Kokkos::ALL(), 0);
    using Update = solvers::detail::AddDeltaUpdateKernel<Real, decltype(field), decltype(delta),
                                                         decltype(flags), Constraint>;
    Kokkos::parallel_for("scalar_solver/update", Policy(exec_, 0, owned_),
        Update{field, delta, flags, ts::detail::BadSystem, static_cast<Real>(options_.outer.relaxation), constrain});
    solution_.commit();
    (void)status_.check();
    refresh_fields(boundary, law, time);
    return {time, norm, solved.iterations};
}

} // namespace krona::solvers::scalar
