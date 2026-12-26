#pragma once

#include <krona/mpi/collectives.hpp>
#include <krona/solvers/incompressible/detail/solver_declaration.hpp>
#include <krona/solvers/scalar/detail/reconstruction.hpp>

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>

namespace krona::solvers::incompressible {

template<class Exec, class Real, class Storage, class Layout>
Real SimpleSolver<Exec, Real, Storage, Layout>::next_time() const {
    if (options_.time_scheme == ts::TimeScheme::Steady) return Real{0};
    mpi::require(accepted_steps_ < std::numeric_limits<std::size_t>::max(),
                 "Incompressible solver: step counter exhausted");
    const Real next = initial_time_ + static_cast<Real>(accepted_steps_ + 1) * static_cast<Real>(options_.time_step);
    mpi::require(std::isfinite(next) && next > time_,
                 "Incompressible solver: time cannot advance");
    return next;
}

template<class Exec, class Real, class Storage, class Layout>
template<class View>
double SimpleSolver<Exec, Real, Storage, Layout>::global_l2(View view, const char* label) const {
    AccumulationReal local = AccumulationReal{0};
    if (owned_ > 0)
        Kokkos::parallel_reduce(label, OwnPolicy(exec_, 0, owned_), detail::SumSquaredKernel<View>{view}, local);
    const AccumulationReal global = mpi::allreduce<mpi::Reduction::sum>(comm_, local);
    mpi::require(std::isfinite(global) && global >= AccumulationReal{0},
                 "Incompressible solver: nonfinite residual norm");
    return std::sqrt(static_cast<double>(global));
}

template<class Exec, class Real, class Storage, class Layout>
double SimpleSolver<Exec, Real, Storage, Layout>::global_boundary_sum(ConstStorageView flux) const {
    AccumulationReal local = AccumulationReal{0};
    if (mesh_.sizes.n_faces > mesh_.sizes.n_inner_faces) {
        Kokkos::parallel_reduce("incompressible_solver/boundary_mass_sum",
            LocalPolicy(exec_, mesh_.sizes.n_inner_faces, mesh_.sizes.n_faces),
            detail::SumRangeKernel<ConstStorageView>{flux}, local);
    }
    const AccumulationReal global = mpi::allreduce<mpi::Reduction::sum>(comm_, local);
    mpi::require(std::isfinite(global), "Incompressible solver: nonfinite boundary mass imbalance");
    return static_cast<double>(global);
}

template<class Exec, class Real, class Storage, class Layout>
auto SimpleSolver<Exec, Real, Storage, Layout>::make_velocity_correction() const {
    if (grad_u_) {
        const auto gu = gr::cell_gradients(grad_u_->view(), 0);
        const auto gv = gr::cell_gradients(grad_u_->view(), 1);
        const auto gw = gr::cell_gradients(grad_u_->view(), 2);
        return detail::VelocityGradientCorrection<decltype(gu), decltype(gv), decltype(gw)>{gu, gv, gw};
    }
    return bp::ZeroVelocityIncrement{};
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary>
void SimpleSolver<Exec, Real, Storage, Layout>::initialize_mass_flux(const Boundary& boundary, Real time) {
    using CondReal = detail::boundary_real_t<std::remove_cvref_t<Boundary>>;
    static_assert(std::is_same_v<Real, CondReal>,
                  "Incompressible solver: Real must match the physical boundary manager's scalar type");
    mpi::require(boundary.execution_space() == exec_,
                 "Incompressible solver: boundary execution instance mismatch");
    velocity_halo_.exchange();
    status_.begin_async();
    const auto flags = status_.template device_flags<detail::SolverDiagnosticGroup>(exec_);
    const df::StencilData<Space> stencil(mesh_, {}, geometry_);
    if (mesh_.sizes.n_inner_faces > 0) {
        Kokkos::parallel_for("incompressible_solver/init_inner_flux",
            LocalPolicy(exec_, 0, mesh_.sizes.n_inner_faces),
            detail::InitialInnerMassFluxKernel<Space, Real, StorageView,
                                               decltype(velocity_.component(0)),
                                               decltype(velocity_.component(1)),
                                               decltype(velocity_.component(2)),
                                               decltype(flags)>{
                stencil, mesh_.sizes.n_own, mesh_.sizes.n_cells, mass_flux_,
                velocity_.component(0), velocity_.component(1), velocity_.component(2),
                rho_, flags, time});
    }
    boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
        using C = std::remove_cvref_t<decltype(condition)>;
        Kokkos::parallel_for("incompressible_solver/init_boundary_flux",
            LocalPolicy(exec_, range.begin, range.end),
            detail::InitialBoundaryMassFluxKernel<Space, Real, CondReal, C, StorageView,
                                                  decltype(velocity_.component(0)),
                                                  decltype(velocity_.component(1)),
                                                  decltype(velocity_.component(2)),
                                                  decltype(flags)>{
                boundary.geometry_view(), mesh_.sizes.n_own, condition, mass_flux_,
                velocity_.component(0), velocity_.component(1), velocity_.component(2),
                rho_, flags, time});
    });
    (void)status_.check();
    mass_flux_initialized_ = true;
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary>
void SimpleSolver<Exec, Real, Storage, Layout>::initialize_history(const Boundary& boundary, Real initial_time) {
    mpi::require(hist_capacity_ > 0 && hist_size_ == 0,
                 "Incompressible solver: expected uninitialized transient history");
    mpi::require(std::isfinite(initial_time),
                 "Incompressible solver: initial time must be finite");
    initialize_mass_flux(boundary, initial_time);
    hist_latest_ = 0;
    hist_size_ = 1;
    if (cells_ > 0) {
        const auto dst = u_hist_[0]->view();
        for (int c = 0; c < 3; ++c) {
            const auto src = Kokkos::subview(velocity_.component(c),
                                             Kokkos::pair<std::size_t, std::size_t>{0, cells_});
            Kokkos::deep_copy(exec_, dst.component(c), src);
        }
    }
    if (faces_ > 0) Kokkos::deep_copy(exec_, m_hist_[0], mass_flux_);
    exec_.fence("Incompressible solver: initial history ready");
    initial_time_ = time_ = initial_time;
    accepted_steps_ = 0;
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class PressureBoundary>
void SimpleSolver<Exec, Real, Storage, Layout>::prepare_pressure_field(
    const Boundary& boundary, const PressureBoundary& pressure_boundary, Real time, bool refresh_twice) {
    using CondReal = detail::boundary_real_t<std::remove_cvref_t<Boundary>>;
    constexpr bool use_default =
        std::is_same_v<std::remove_cvref_t<PressureBoundary>, detail::DefaultPressureBoundary>;
    const auto update = [&](auto correction) {
        status_.begin_async();
        if constexpr (use_default) {
            const auto p_bc = inc::pressure_boundary_view(boundary);
            inc::fill_pressure_boundary_async(p_bc, pressure_.component(0), status_, correction, time);
            if (options_.extrapolate_inlet_pressure) {
                const auto flags = status_.template device_flags<detail::SolverDiagnosticGroup>(exec_);
                const auto gp_reader = gr::cell_gradients(grad_p_.view());
                boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
                    using C = std::remove_cvref_t<decltype(condition)>;
                    if constexpr (std::is_same_v<bp::condition_type_t<C>, bp::VelocityInlet<CondReal>>) {
                        Kokkos::parallel_for("incompressible_solver/extrapolate_inlet_p",
                            LocalPolicy(exec_, range.begin, range.end),
                            detail::ExtrapolateInletPressureKernel<Space, Real, CondReal, C,
                                                                   decltype(pressure_.component(0)),
                                                                   decltype(gp_reader),
                                                                   decltype(flags)>{
                                boundary.geometry_view(), mesh_.sizes.n_own,
                                pressure_.component(0), gp_reader, flags, time});
                    }
                });
            }
        } else {
            using PBReal = inc::detail::scalar_boundary_real_t<std::remove_cvref_t<PressureBoundary>>;
            static_assert(std::is_same_v<Real, PBReal>,
                          "Incompressible solver: Real must match the physical pressure boundary's scalar type");
            inc::fill_pressure_boundary_async(pressure_boundary, pressure_.component(0), status_, correction, time);
        }
        (void)status_.check();
        pressure_gradient_.apply_async(pressure_, grad_p_.view());
        grad_p_halo_.exchange();
    };
    pressure_halo_.exchange();
    if (options_.nonorthogonal_correction) {
        update(gr::GradientCorrection{gr::cell_gradients(grad_p_.view())});
        if (refresh_twice) update(gr::GradientCorrection{gr::cell_gradients(grad_p_.view())});
    } else {
        update(gr::NoCorrection{});
        if (refresh_twice && use_default && options_.extrapolate_inlet_pressure) update(gr::NoCorrection{});
    }
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary>
void SimpleSolver<Exec, Real, Storage, Layout>::prepare_velocity_derivatives(const Boundary& boundary, Real time) {
    if (!vel_deriv_halo_) return;
    using CondReal = detail::boundary_real_t<std::remove_cvref_t<Boundary>>;
    const auto fill_boundary = [&](auto correction) {
        status_.begin_async();
        const auto flags = status_.template device_flags<detail::SolverDiagnosticGroup>(exec_);
        boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible_solver/fill_velocity_boundary",
                LocalPolicy(exec_, range.begin, range.end),
                detail::FillVelocityBoundaryKernel<Space, Real, CondReal, C,
                                                   decltype(velocity_.component(0)),
                                                   decltype(velocity_.component(1)),
                                                   decltype(velocity_.component(2)),
                                                   decltype(correction), decltype(flags)>{
                    boundary.geometry_view(), mesh_.sizes.n_own, condition,
                    velocity_.component(0), velocity_.component(1), velocity_.component(2),
                    correction, flags, time});
        });
        (void)status_.check();
    };
    // Only gradients and cell limiters read extended velocity boundary slots; quadratic fits use real cells only.
    if (velocity_gradient_ || cell_stencil_) {
        if (options_.nonorthogonal_correction && grad_u_) {
            const auto gu = gr::cell_gradients(grad_u_->view(), 0);
            const auto gv = gr::cell_gradients(grad_u_->view(), 1);
            const auto gw = gr::cell_gradients(grad_u_->view(), 2);
            fill_boundary(detail::VelocityGradientCorrection<decltype(gu), decltype(gv), decltype(gw)>{gu, gv, gw});
        } else {
            fill_boundary(bp::ZeroVelocityIncrement{});
        }
    }
    if (velocity_gradient_) velocity_gradient_->apply_async(velocity_, grad_u_->view());
    if (quadratic_) quadratic_->fit_async(exec_, fields::pack(velocity_));
    if (cell_stencil_ && options_.nonorthogonal_correction && grad_u_) {
        const auto gu = gr::cell_gradients(grad_u_->view(), 0);
        const auto gv = gr::cell_gradients(grad_u_->view(), 1);
        const auto gw = gr::cell_gradients(grad_u_->view(), 2);
        fill_boundary(detail::VelocityGradientCorrection<decltype(gu), decltype(gv), decltype(gw)>{gu, gv, gw});
    }
    if (!stencil_) vel_deriv_halo_->exchange();
}

template<class Exec, class Real, class Storage, class Layout>
void SimpleSolver<Exec, Real, Storage, Layout>::snapshot_previous_iterate() {
    if (cells_ > 0) {
        const auto dst = velocity_prev_.view();
        for (int c = 0; c < 3; ++c) {
            const auto src = Kokkos::subview(velocity_.component(c),
                                             Kokkos::pair<std::size_t, std::size_t>{0, cells_});
            Kokkos::deep_copy(exec_, dst.component(c), src);
        }
    }
    if (faces_ > 0) Kokkos::deep_copy(exec_, mass_flux_prev_, mass_flux_);
}

template<class Exec, class Real, class Storage, class Layout>
void SimpleSolver<Exec, Real, Storage, Layout>::accept_current_step() {
    velocity_halo_.exchange();
    const std::size_t slot = (hist_size_ == 0 || hist_capacity_ == 1) ? 0 : (1 - hist_latest_);
    if (cells_ > 0) {
        const auto dst = u_hist_[slot]->view();
        for (int c = 0; c < 3; ++c) {
            const auto src = Kokkos::subview(velocity_.component(c),
                                             Kokkos::pair<std::size_t, std::size_t>{0, cells_});
            Kokkos::deep_copy(exec_, dst.component(c), src);
        }
    }
    if (faces_ > 0) Kokkos::deep_copy(exec_, m_hist_[slot], mass_flux_);
    exec_.fence("Incompressible solver: accepted step ready");
    hist_latest_ = slot;
    if (hist_size_ < hist_capacity_) ++hist_size_;
    ++accepted_steps_;
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Visit>
void SimpleSolver<Exec, Real, Storage, Layout>::with_momentum_convection_residual(
    const Boundary& boundary, Real time, const Visit& visit) {
    const auto flux = cv::FaceMassFlux<StorageView>{mass_flux_};
    const transport::UniformCoefficient<Real> rho_face{rho_};
    if (!convection_) {
        visit([](std::size_t, auto) {});
        return;
    }
    if (!stencil_) {
        visit([&](std::size_t c, auto r_c) {
            convection_->add_residual_async(velocity_.component(static_cast<int>(c)), r_c, boundary,
                                            status_, flux, cv::NoReconstruction{},
                                            inc::velocity_inflow(c, rho_face), time);
        });
        return;
    }

    const auto values = fields::pack(velocity_);
    const auto factors = fields::pack(factors_->view());
    const auto limit = options_.reconstruction.cell_limiter;
    const auto with_traces = [&](const auto& inner, const auto& boundary_trace) {
        const auto traces = rec::FaceTraces{inner, boundary_trace, *stencil_};
        const auto checks = rec::FaceChecks{traces};
        if (limit == ts::CellLimiter::BarthJespersen) {
            rec::compute_limiters_async<Real>(exec_, values, *cell_stencil_, checks, factors);
        } else if (limit == ts::CellLimiter::Venkatakrishnan) {
            const auto eps = static_cast<Real>(options_.reconstruction.regularization);
            rec::compute_limiters_async<Real>(exec_, values, *cell_stencil_, checks, factors,
                rec::Venkatakrishnan{rec::ConstantRegularization<Real>{eps}});
        }
        vel_deriv_halo_->exchange();
        const auto limited = rec::limited(traces, factors);
        visit([&](std::size_t c, auto r_c) {
            const auto recon = cv::make_reconstruction(limited, values, c);
            convection_->add_residual_async(velocity_.component(static_cast<int>(c)), r_c, boundary,
                                            status_, flux, recon,
                                            inc::velocity_inflow(c, rho_face), time);
        });
    };
    if (quadratic_) {
        const auto trace = rec::Trace{rec::PointSides{}, quadratic_->formula()};
        with_traces(trace, trace);
    } else {
        const auto gradients = rec::gradient_pack(grad_u_->view());
        const auto boundary_trace = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
        solvers::scalar::detail::with_reconstruction<Real>(options_.reconstruction, gradients,
            [&](auto inner) { with_traces(inner, boundary_trace); });
    }
}

template<class Exec, class Real, class Storage, class Layout>
std::array<int, 3> SimpleSolver<Exec, Real, Storage, Layout>::solve_momentum_deltas(
    const std::array<double, 3>& mom_res) {
    std::array<int, 3> iters{};
    const auto r_view = mom_r_.view();
    for (std::size_t c = 0; c < 3; ++c) {
        const auto rhs_col = Kokkos::subview(mom_rhs_.overwrite(exec_), Kokkos::ALL(), 0);
        if (owned_ > 0) Kokkos::deep_copy(exec_, rhs_col, r_view.component(static_cast<int>(c)));
        mom_rhs_.commit();
        const auto solved = mom_linear_.solve_from_zero(mom_rhs_, mom_sol_, mom_res[c], exec_);
        mpi::require(solved.converged, "Incompressible solver: momentum linear solve did not converge");
        iters[c] = solved.iterations;

        status_.begin_async();
        const auto flags = status_.template device_flags<detail::SolverDiagnosticGroup>(exec_);
        const auto sol = mom_sol_.read(exec_);
        auto u_c = velocity_.component(static_cast<int>(c));
        if (owned_ > 0) {
            Kokkos::parallel_for("incompressible_solver/add_delta_u", OwnPolicy(exec_, 0, owned_),
                detail::AddDeltaUpdateKernel<Real, decltype(u_c), decltype(sol), decltype(flags)>{
                    u_c, sol, flags});
        }
        mom_sol_.commit();
        (void)status_.check();
    }
    return iters;
}

template<class Exec, class Real, class Storage, class Layout>
const typename SimpleSolver<Exec, Real, Storage, Layout>::MaskView&
SimpleSolver<Exec, Real, Storage, Layout>::ensure_pin_mask() {
    if (!pin_mask_) {
        pin_selection_ = inc::select_pressure_pin(comm_, mesh_.sizes.n_own);
        pin_mask_.emplace(inc::build_pin_mask_from_halo(
            mesh_, halo_plan_, comm_, options_.pressure_pin_tag, exec_, *pin_selection_));
    }
    return *pin_mask_;
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary>
void SimpleSolver<Exec, Real, Storage, Layout>::solve_pressure_correction(
    const Boundary& boundary, Real time, IterationRecord& record) {
    const auto p_bc = inc::pressure_correction_boundary_view(boundary);
    const transport::UniformCoefficient<Real> rho_face{rho_};
    const auto p_diff_law = transport::IsotropicDiffusion{inc::pressure_diffusivity(rho_face, d_p_.view().component(0))};

    const auto p_vals = p_matrix_.overwrite_values(exec_);
    Kokkos::deep_copy(exec_, p_vals, SolverReal{0});
    Kokkos::deep_copy(exec_, base_p_rhs_, SolverReal{0});
    const ts::MatrixView<decltype(p_vals), decltype(assembly_.entry_map())> p_mat{p_vals, assembly_.entry_map()};

    // Fresh diagnostic batch so HasAnchor reflects only the Poisson boundary conditions.
    status_.begin_async();
    p_diffusion_.add_jacobian_async(p_mat, p_bc, status_, p_diff_law, time);
    inc::add_continuity_source_async<Real>(mesh_, connectivity_, base_p_rhs_, mass_flux_star_, status_);
    const auto p_report = status_.check();
    const bool local_anchor = ts::has_local_diffusion_anchor(p_report);

    record.continuity_residual = global_l2(base_p_rhs_, "incompressible_solver/continuity_norm");
    const bool anchored = inc::has_global_diffusion_anchor(comm_, local_anchor);
    auto raw_compat_opts = options_.compatibility;
    raw_compat_opts.fail_on_incompatible = false;
    const auto compat = inc::check_pressure_compatibility(
        comm_, exec_, mesh_, base_p_rhs_, mass_flux_star_, anchored, raw_compat_opts);
    if (!compat.anchored) {
        AccumulationReal local_abs[2]{AccumulationReal{0}, AccumulationReal{0}};
        if (mesh_.sizes.n_inner_faces > 0) {
            Kokkos::parallel_reduce("incompressible_solver/inner_flux_abs_sum",
                LocalPolicy(exec_, 0, mesh_.sizes.n_inner_faces),
                detail::SumAbsRangeKernel<StorageView>{mass_flux_star_}, local_abs[0]);
        }
        if (mesh_.sizes.n_faces > mesh_.sizes.n_inner_faces) {
            Kokkos::parallel_reduce("incompressible_solver/boundary_flux_abs_sum",
                LocalPolicy(exec_, mesh_.sizes.n_inner_faces, mesh_.sizes.n_faces),
                detail::SumAbsRangeKernel<StorageView>{mass_flux_star_}, local_abs[1]);
        }
        AccumulationReal global_abs[2]{};
        mpi::allreduce<mpi::Reduction::sum>(
            comm_, std::span<const AccumulationReal>{local_abs},
            std::span<AccumulationReal>{global_abs});
        const AccumulationReal global_bf_abs = global_abs[1];
        const AccumulationReal global_all_abs = global_abs[0] + global_abs[1];

        // Physical mass balance depends only on outer boundary fluxes; internal fluxes cancel identically.
        // Allow only the rounding error from computing or storing individual boundary face fluxes.
        const AccumulationReal boundary_roundoff_eps = std::max(
            static_cast<AccumulationReal>(Kokkos::epsilon_v<Real>),
            static_cast<AccumulationReal>(Kokkos::epsilon_v<Storage>));
        const AccumulationReal boundary_roundoff =
            static_cast<AccumulationReal>(4) * boundary_roundoff_eps * global_bf_abs;
        const AccumulationReal boundary_limit = std::max(
            options_.compatibility.absolute_tolerance +
                options_.compatibility.relative_tolerance * global_bf_abs,
            boundary_roundoff);
        const bool boundary_ok =
            std::isfinite(compat.boundary_flux) && std::isfinite(global_bf_abs) &&
            (std::abs(compat.boundary_flux) <= boundary_limit);

        // Bound only the rounding error introduced while assembling and summing the Poisson RHS.
        const AccumulationReal assembly_eps = std::max(
            static_cast<AccumulationReal>(Kokkos::epsilon_v<SolverReal>),
            static_cast<AccumulationReal>(Kokkos::epsilon_v<AccumulationReal>));
        const AccumulationReal assembly_roundoff =
            static_cast<AccumulationReal>(1024) * assembly_eps * global_all_abs;
        const AccumulationReal user_rhs_limit =
            options_.compatibility.absolute_tolerance +
            options_.compatibility.relative_tolerance * compat.scale;
        const AccumulationReal assembly_defect = compat.imbalance + compat.boundary_flux;
        const bool rhs_ok =
            std::isfinite(compat.imbalance) && std::isfinite(compat.scale) &&
            std::isfinite(global_all_abs) &&
            (std::abs(assembly_defect) <= std::max(user_rhs_limit, assembly_roundoff));

        if ((!boundary_ok || !rhs_ok) && options_.compatibility.fail_on_incompatible)
            mpi::fatal("Incompressible continuity: incompatible pure-Neumann pressure-correction RHS");
    }
    record.pressure_anchored = compat.anchored;
    record.pressure_compatibility_imbalance = static_cast<double>(compat.imbalance);
    last_anchored_ = compat.anchored;

    const int passes = options_.poisson_passes();
    const auto grad_pp_reader = gr::cell_gradients(grad_p_prime_.view());
    int total_p_iters = 0;

    for (int pass = 0; pass < passes; ++pass) {
        const bool last_pass = (pass + 1 == passes);
        const auto rhs_col = Kokkos::subview(p_rhs_.overwrite(exec_), Kokkos::ALL(), 0);
        if (owned_ > 0) Kokkos::deep_copy(exec_, rhs_col, base_p_rhs_);

        if (pass == 0) {
            if (!compat.anchored) {
                const auto& mask = ensure_pin_mask();
                status_.begin_async();
                const ts::SystemView p_sys{p_vals, rhs_col, assembly_.entry_map()};
                inc::pin_pressure_system_async(mesh_, p_sys, mask, status_);
                (void)status_.check();
            }
            p_matrix_.commit();
        } else {
            status_.begin_async();
            p_diffusion_.add_correction_async(rhs_col, p_bc, status_, p_diff_law,
                                              gr::GradientCorrection{grad_pp_reader}, time);
            (void)status_.check();
            if (!compat.anchored) {
                const auto& mask = ensure_pin_mask();
                if (owned_ > 0) {
                    Kokkos::parallel_for("incompressible_solver/zero_pinned_rhs", OwnPolicy(exec_, 0, owned_),
                        detail::ZeroPinnedRhsKernel<decltype(rhs_col), MaskView>{rhs_col, mask});
                }
            }
        }

        const double p_rhs_norm = global_l2(rhs_col, "incompressible_solver/p_rhs_norm");
        p_rhs_.commit();
        const auto solved = p_linear_.solve_from_zero(p_rhs_, p_sol_, p_rhs_norm, exec_);
        mpi::require(solved.converged, "Incompressible solver: pressure-correction linear solve did not converge");
        total_p_iters += solved.iterations;

        p_sol_.copy_to_component(p_prime_.view().component(0), exec_);

        // Strict post-solve order: (1) halo-exchange p'^{(k+1)}, (2) correct m_f using frozen grad(p')^{(k)},
        // (3) fill p' boundary slots and recompute grad(p')^{(k+1)}.
        p_prime_halo_.exchange();

        const auto apply_post_solve = [&](auto frozen_corr) {
            status_.begin_async();
            if (last_pass) {
                inc::correct_face_fluxes_async<Real>(
                    mesh_, geometry_, p_bc, mass_flux_star_, mass_flux_,
                    p_prime_.view().component(0), p_diff_law.coefficient, status_, frozen_corr, time);
            }
            inc::fill_pressure_boundary_async(
                p_bc, p_prime_.view().component(0), status_, frozen_corr, time);
            (void)status_.check();
        };
        if (pass == 0) apply_post_solve(gr::NoCorrection{});
        else apply_post_solve(gr::GradientCorrection{grad_pp_reader});

        pressure_gradient_.apply_async(p_prime_.view(), grad_p_prime_.view());
        if (!last_pass) grad_p_prime_halo_.exchange();
    }
    record.pressure_linear_iterations = total_p_iters;
}

template<class Exec, class Real, class Storage, class Layout>
void SimpleSolver<Exec, Real, Storage, Layout>::update_fields_and_check_continuity(IterationRecord& record) {
    const auto grad_pp_reader = gr::cell_gradients(grad_p_prime_.view());
    const Real alpha_p = static_cast<Real>(options_.pressure_relaxation);
    if (owned_ > 0) Kokkos::deep_copy(exec_, cont_check_, SolverReal{0});
    status_.begin_async();
    inc::apply_velocity_correction_async<Real>(
        mesh_.sizes.n_own, velocity_.component(0), velocity_.component(1), velocity_.component(2),
        d_p_.view().component(0), grad_pp_reader, status_);
    inc::apply_pressure_correction_async<Real>(
        mesh_.sizes.n_own, pressure_.component(0), p_prime_.view().component(0), alpha_p, status_);
    inc::add_continuity_source_async<Real>(mesh_, connectivity_, cont_check_, mass_flux_, status_);
    (void)status_.check();

    record.post_correction_continuity_residual =
        global_l2(cont_check_, "incompressible_solver/post_continuity_norm");
    record.boundary_mass_imbalance = global_boundary_sum(mass_flux_);
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Viscosity, class BodyForce, class PressureBoundary,
         class TimeTerm, class RcTransient>
SolveResult SimpleSolver<Exec, Real, Storage, Layout>::run_simple_loop(
    const Boundary& boundary, const Viscosity& viscosity, const BodyForce& body_force,
    const PressureBoundary& pressure_boundary,
    Real time, const TimeTerm& add_time, const RcTransient& run_rhie_chow) {
    using CondReal = detail::boundary_real_t<std::remove_cvref_t<Boundary>>;
    static_assert(std::is_same_v<Real, CondReal>,
                  "Incompressible solver: Real must match the physical boundary manager's scalar type");
    mpi::require(boundary.execution_space() == exec_,
                 "Incompressible solver: boundary execution instance mismatch");

    SolveResult result;
    result.history.reserve(static_cast<std::size_t>(options_.max_iterations));
    const Real alpha_u = static_cast<Real>(options_.velocity_relaxation);
    const transport::UniformCoefficient<Real> rho_face{rho_};
    const transport::UniformCoefficient<Real> bulk_visc{static_cast<Real>(options_.bulk_viscosity)};
    const transport::IsotropicDiffusion<Viscosity> mu_law{viscosity};
    const auto r_view = mom_r_.view();
    auto rx = r_view.component(0);
    auto ry = r_view.component(1);
    auto rz = r_view.component(2);
    auto ux = velocity_.component(0);
    auto uy = velocity_.component(1);
    auto uz = velocity_.component(2);

    struct ScratchEntries { inc::IdentityDiagonal<Space> diagonal; };
    double mom_ref = 0.0;
    double cont_ref = 0.0;

    for (int iter = 0; iter < options_.max_iterations; ++iter) {
        IterationRecord rec{};
        rec.iteration = iter;

        velocity_halo_.exchange();
        snapshot_previous_iterate();
        prepare_pressure_field(boundary, pressure_boundary, time, iter == 0);
        prepare_velocity_derivatives(boundary, time);

        // Assemble shared momentum CSR matrix and 3 delta-form residuals.
        const auto mom_vals = mom_matrix_.overwrite_values(exec_);
        Kokkos::deep_copy(exec_, mom_vals, SolverReal{0});
        Kokkos::deep_copy(exec_, bc_diag_, Storage{0});
        mom_r_.fill_async(exec_, SolverReal{0});

        const ts::MatrixView<decltype(mom_vals), decltype(assembly_.entry_map())>
            mom_mat{mom_vals, assembly_.entry_map()};
        const inc::MomentumSystemView<StorageView, decltype(rx), decltype(ry), decltype(rz), ScratchEntries>
            bc_scratch{bc_diag_, rx, ry, rz, {inc::IdentityDiagonal<Space>{owned_}}};
        const cv::FaceMassFlux<StorageView> flux{mass_flux_};
        const detail::VelocityReader<decltype(ux), decltype(uy), decltype(uz), Real> prev_u{ux, uy, uz};
        const auto grad_p_reader = gr::cell_gradients(grad_p_.view());

        status_.begin_async();
        add_time(mom_mat, fields::pack(velocity_), fields::pack(rx, ry, rz), status_);
        if (convection_) convection_->add_jacobian_async(mom_mat, boundary, status_, flux, time);
        mom_diffusion_.add_inner_jacobian_async(mom_mat, status_, {}, mu_law, time);

        const auto add_momentum_rhs = [&](auto vel_corr) {
            inc::add_momentum_boundary_async(bc_scratch, boundary, status_, viscosity, prev_u,
                                             inc::flux_normal_speed(flux, rho_face), vel_corr, time);
        };
        if (options_.nonorthogonal_correction && grad_u_) {
            const auto gu = gr::cell_gradients(grad_u_->view(), 0);
            const auto gv = gr::cell_gradients(grad_u_->view(), 1);
            const auto gw = gr::cell_gradients(grad_u_->view(), 2);
            add_momentum_rhs(detail::VelocityGradientCorrection<decltype(gu), decltype(gv), decltype(gw)>{gu, gv, gw});
        } else {
            add_momentum_rhs(bp::ZeroVelocityIncrement{});
        }

        with_momentum_convection_residual(boundary, time, [&](const auto& add_conv) {
            for (std::size_t c = 0; c < 3; ++c) {
                auto r_c = r_view.component(static_cast<int>(c));
                add_conv(c, r_c);
                if (options_.nonorthogonal_correction && grad_u_) {
                    const auto g_c = gr::cell_gradients(grad_u_->view(), static_cast<int>(c));
                    mom_diffusion_.add_inner_residual_async(
                        velocity_.component(static_cast<int>(c)), r_c, status_, {}, mu_law,
                        gr::GradientCorrection{g_c}, time);
                } else {
                    mom_diffusion_.add_inner_residual_async(
                        velocity_.component(static_cast<int>(c)), r_c, status_, {}, mu_law,
                        gr::NoCorrection{}, time);
                }
            }
        });

        inc::add_pressure_source_async(sources_, rx, ry, rz, grad_p_reader, status_);
        if (options_.transpose_viscous) {
            const auto gu = gr::cell_gradients(grad_u_->view(), 0);
            const auto gv = gr::cell_gradients(grad_u_->view(), 1);
            const auto gw = gr::cell_gradients(grad_u_->view(), 2);
            inc::add_transpose_viscous_async<Real, inc::TransposeViscous>(
                mesh_, connectivity_, geometry_, boundary, rx, ry, rz, gu, gv, gw,
                viscosity, status_, bulk_visc, time, inc::TransposeViscous{});
        }
        if constexpr (!std::is_same_v<std::remove_cvref_t<BodyForce>, detail::NoMomentumSource>) {
            const auto s_flags = status_.template device_flags<detail::SolverDiagnosticGroup>(exec_);
            if (owned_ > 0) {
                Kokkos::parallel_for("incompressible_solver/body_force", OwnPolicy(exec_, 0, owned_),
                    detail::AddMomentumBodyForceKernel<Real, decltype(mesh_.geometry.cell_volume),
                                                       decltype(rx), decltype(ry), decltype(rz),
                                                       BodyForce, decltype(s_flags)>{
                        mesh_.geometry.cell_volume, rx, ry, rz, body_force, s_flags});
            }
        }
        inc::merge_momentum_boundary_diagonal_async<Real>(mom_mat, bc_diag_, ux, uy, uz, rx, ry, rz, status_);
        (void)status_.check();

        rec.momentum_residual[0] = global_l2(rx, "incompressible_solver/mom_res_x");
        rec.momentum_residual[1] = global_l2(ry, "incompressible_solver/mom_res_y");
        rec.momentum_residual[2] = global_l2(rz, "incompressible_solver/mom_res_z");
        rec.total_momentum_residual = std::sqrt(
            rec.momentum_residual[0] * rec.momentum_residual[0] +
            rec.momentum_residual[1] * rec.momentum_residual[1] +
            rec.momentum_residual[2] * rec.momentum_residual[2]);

        status_.begin_async();
        inc::apply_momentum_relaxation_async<Real>(
            mom_mat, mesh_.geometry.cell_volume, d_p_.view().component(0), alpha_u, status_);
        (void)status_.check();
        mom_matrix_.commit();
        d_p_halo_.exchange();

        rec.momentum_linear_iterations = solve_momentum_deltas(rec.momentum_residual);
        velocity_halo_.exchange();

        // Compute Rhie-Chow face mass flux with under-relaxation and optional transient lag.
        status_.begin_async();
        const auto run_rc = [&](auto vel_corr) {
            if (alpha_u < Real{1}) {
                const auto u_prev = velocity_prev_.view();
                run_rhie_chow(inc::relaxation_lag<Real>(
                                  alpha_u, mass_flux_prev_,
                                  u_prev.component(0), u_prev.component(1), u_prev.component(2)),
                              vel_corr);
            } else {
                run_rhie_chow(inc::NoRelaxationLag{}, vel_corr);
            }
        };
        if (options_.nonorthogonal_correction && grad_u_) {
            const auto gu = gr::cell_gradients(grad_u_->view(), 0);
            const auto gv = gr::cell_gradients(grad_u_->view(), 1);
            const auto gw = gr::cell_gradients(grad_u_->view(), 2);
            run_rc(detail::VelocityGradientCorrection<decltype(gu), decltype(gv), decltype(gw)>{gu, gv, gw});
        } else {
            run_rc(bp::ZeroVelocityIncrement{});
        }
        (void)status_.check();

        solve_pressure_correction(boundary, time, rec);
        update_fields_and_check_continuity(rec);

        mom_ref = std::max(mom_ref, rec.total_momentum_residual);
        cont_ref = std::max(cont_ref, rec.continuity_residual);
        rec.momentum_relative_residual = mom_ref > 0.0 ? rec.total_momentum_residual / mom_ref : 0.0;
        rec.continuity_relative_residual = cont_ref > 0.0 ? rec.continuity_residual / cont_ref : 0.0;

        const double mom_limit = std::max(options_.absolute_tolerance,
                                          options_.momentum_tolerance * mom_ref);
        const double cont_limit = std::max(options_.absolute_tolerance,
                                           options_.continuity_tolerance * cont_ref);
        const bool converged =
            (rec.total_momentum_residual <= mom_limit) && (rec.continuity_residual <= cont_limit);

        result.pressure_anchored = rec.pressure_anchored;
        result.history.push_back(rec);
        result.iterations = iter + 1;
        if (converged) {
            result.converged = true;
            break;
        }
    }
    exec_.fence("Incompressible solver: SIMPLE loop complete");
    return result;
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Viscosity, class BodyForce, class PressureBoundary>
SolveResult SimpleSolver<Exec, Real, Storage, Layout>::solve_steady(
    const Boundary& boundary, const Viscosity& viscosity, const BodyForce& body_force,
    const PressureBoundary& pressure_boundary) {
    mpi::require(hist_capacity_ == 0,
                 "Incompressible solver: solve_steady requires the steady time scheme");
    if (!mass_flux_initialized_) initialize_mass_flux(boundary, Real{0});

    const transport::UniformCoefficient<Real> rho_face{rho_};
    const auto grad_p_reader = gr::cell_gradients(grad_p_.view());
    return run_simple_loop(
        boundary, viscosity, body_force, pressure_boundary, Real{0},
        [](const auto&, const auto&, const auto&, auto&) {},
        [&](auto relax_lag, auto vel_corr) {
            inc::compute_rhie_chow_mass_flux_async<Real>(
                mesh_, geometry_, boundary, mass_flux_star_,
                velocity_.component(0), velocity_.component(1), velocity_.component(2),
                pressure_.component(0), grad_p_reader, d_p_.view().component(0),
                rho_face, status_, Real{0}, relax_lag, inc::NoTransientLag{}, vel_corr);
        });
}

template<class Exec, class Real, class Storage, class Layout>
template<class Boundary, class Viscosity, class BodyForce, class PressureBoundary>
StepResult<Real> SimpleSolver<Exec, Real, Storage, Layout>::advance(
    const Boundary& boundary, const Viscosity& viscosity, const BodyForce& body_force,
    const PressureBoundary& pressure_boundary) {
    mpi::require(hist_capacity_ > 0 && hist_size_ > 0,
                 "Incompressible solver: initialize transient history before advancing");
    const Real next = next_time();
    const Real dt = static_cast<Real>(options_.time_step);
    const MassProvider mass_new{mesh_.geometry.cell_volume, rho_};
    const transport::UniformCoefficient<Real> rho_face{rho_};
    const auto grad_p_reader = gr::cell_gradients(grad_p_.view());
    const bool use_bdf2 = (options_.time_scheme == ts::TimeScheme::Bdf2 && hist_size_ == 2);
    const ts::TimeScheme active_scheme = use_bdf2 ? ts::TimeScheme::Bdf2 : ts::TimeScheme::BackwardEuler;

    SolveResult solve;
    if (use_bdf2) {
        const auto deriv = nt::Bdf2{}.coefficients(dt);
        const auto u0 = u_hist_[hist_latest_]->view();
        const auto u1 = u_hist_[1 - hist_latest_]->view();
        const auto hist3 = tt::time_history(tt::TimeLevel{mass_new, u0}, tt::TimeLevel{mass_new, u1});
        const inc::TransientLevel<StorageView, decltype(u0.component(0)), decltype(u0.component(1)),
                                    decltype(u0.component(2)), transport::UniformCoefficient<Real>>
            lvl0{m_hist_[hist_latest_], u0.component(0), u0.component(1), u0.component(2), rho_face};
        const inc::TransientLevel<StorageView, decltype(u1.component(0)), decltype(u1.component(1)),
                                    decltype(u1.component(2)), transport::UniformCoefficient<Real>>
            lvl1{m_hist_[1 - hist_latest_], u1.component(0), u1.component(1), u1.component(2), rho_face};
        solve = run_simple_loop(
            boundary, viscosity, body_force, pressure_boundary, next,
            [&](auto mom_mat, auto u_pack, auto r_pack, auto& st) {
                temporal1_.add_jacobian_async(mom_mat, st, deriv, mass_new);
                temporal3_.add_residual_async(u_pack, r_pack, st, deriv, mass_new, hist3);
            },
            [&](auto relax_lag, auto vel_corr) {
                if (options_.transient_rhie_chow_lag) {
                    inc::compute_rhie_chow_mass_flux_async<Real>(
                        mesh_, geometry_, boundary, mass_flux_star_,
                        velocity_.component(0), velocity_.component(1), velocity_.component(2),
                        pressure_.component(0), grad_p_reader, d_p_.view().component(0),
                        rho_face, status_, next, relax_lag,
                        inc::transient_lag(deriv, Kokkos::Array{lvl0, lvl1}), vel_corr);
                } else {
                    inc::compute_rhie_chow_mass_flux_async<Real>(
                        mesh_, geometry_, boundary, mass_flux_star_,
                        velocity_.component(0), velocity_.component(1), velocity_.component(2),
                        pressure_.component(0), grad_p_reader, d_p_.view().component(0),
                        rho_face, status_, next, relax_lag, inc::NoTransientLag{}, vel_corr);
                }
            });
    } else {
        const auto deriv = nt::BackwardEuler{}.coefficients(dt);
        const auto u0 = u_hist_[hist_latest_]->view();
        const auto hist3 = tt::time_history(tt::TimeLevel{mass_new, u0});
        const inc::TransientLevel<StorageView, decltype(u0.component(0)), decltype(u0.component(1)),
                                    decltype(u0.component(2)), transport::UniformCoefficient<Real>>
            lvl0{m_hist_[hist_latest_], u0.component(0), u0.component(1), u0.component(2), rho_face};
        solve = run_simple_loop(
            boundary, viscosity, body_force, pressure_boundary, next,
            [&](auto mom_mat, auto u_pack, auto r_pack, auto& st) {
                temporal1_.add_jacobian_async(mom_mat, st, deriv, mass_new);
                temporal3_.add_residual_async(u_pack, r_pack, st, deriv, mass_new, hist3);
            },
            [&](auto relax_lag, auto vel_corr) {
                if (options_.transient_rhie_chow_lag) {
                    inc::compute_rhie_chow_mass_flux_async<Real>(
                        mesh_, geometry_, boundary, mass_flux_star_,
                        velocity_.component(0), velocity_.component(1), velocity_.component(2),
                        pressure_.component(0), grad_p_reader, d_p_.view().component(0),
                        rho_face, status_, next, relax_lag,
                        inc::transient_lag(deriv, Kokkos::Array{lvl0}), vel_corr);
                } else {
                    inc::compute_rhie_chow_mass_flux_async<Real>(
                        mesh_, geometry_, boundary, mass_flux_star_,
                        velocity_.component(0), velocity_.component(1), velocity_.component(2),
                        pressure_.component(0), grad_p_reader, d_p_.view().component(0),
                        rho_face, status_, next, relax_lag, inc::NoTransientLag{}, vel_corr);
                }
            });
    }

    accept_current_step();
    time_ = next;
    return {next, active_scheme, std::move(solve)};
}

} // namespace krona::solvers::incompressible
