#pragma once

#include <krona/solvers/incompressible/detail/solver_declaration.hpp>

#include <algorithm>
#include <cmath>

namespace krona::solvers::incompressible {

template<class Exec, class Real, class Storage, class Layout>
SimpleSolver<Exec, Real, Storage, Layout>::SimpleSolver(
    const mesh::host::MeshPart& host,
    Mesh mesh,
    mesh::device::AuxConnectivityView<Space> connectivity,
    mesh::device::AuxGeometryView<Space> geometry,
    mesh::host::HaloPlanView halo_plan,
    VelocityField velocity,
    PressureField pressure,
    Options options,
    mpi::CommView comm,
    Exec exec)
    : exec_(exec),
      comm_(comm),
      options_(checked(std::move(options))),
      rho_(static_cast<Real>(options_.density)),
      mesh_(mesh),
      connectivity_(connectivity),
      geometry_(geometry),
      halo_plan_(halo_plan),
      velocity_(velocity),
      pressure_(pressure),
      owned_(static_cast<std::size_t>(mesh.sizes.n_own)),
      cells_(static_cast<std::size_t>(mesh.sizes.n_cells)),
      faces_(static_cast<std::size_t>(mesh.sizes.n_faces)),
      sources_(mesh, exec),
      temporal1_(owned_, exec),
      temporal3_(owned_, exec),
      assembly_(host, comm, exec),
      mom_matrix_(assembly_.pattern()),
      mom_rhs_(mom_matrix_.distribution()),
      mom_sol_(mom_matrix_.distribution()),
      mom_linear_(mom_matrix_, options_.momentum_linear),
      p_matrix_(assembly_.pattern()),
      p_rhs_(p_matrix_.distribution()),
      p_sol_(p_matrix_.distribution()),
      p_linear_(p_matrix_, options_.pressure_linear),
      status_(exec),
      mom_diffusion_(df::DiffusionPlan<Exec, Real>{mesh, connectivity, geometry, comm, exec,
                                                   options_.diffusion_geometry}),
      p_diffusion_(df::DiffusionPlan<Exec, Real>{mesh, connectivity, geometry, comm, exec,
                                                 options_.diffusion_geometry}),
      pressure_gradient_(mesh, connectivity, geometry, options_.gradient, exec),
      velocity_prev_("incompressible_solver/u_prev", cells_, fields::FieldLocation::Cell, exec),
      p_prime_("incompressible_solver/p_prime", pressure_gradient_.required_input_size(),
               fields::FieldLocation::CellExtnd, exec),
      d_p_("incompressible_solver/d_p", cells_, fields::FieldLocation::Cell, exec),
      grad_p_("incompressible_solver/grad_p", cells_, fields::FieldLocation::Cell, exec),
      grad_p_prime_("incompressible_solver/grad_p_prime", cells_, fields::FieldLocation::Cell, exec),
      mom_r_("incompressible_solver/mom_r", owned_, fields::FieldLocation::OwnCell, exec),
      bc_diag_(Kokkos::view_alloc(exec, "incompressible_solver/bc_diag"), owned_),
      mass_flux_(Kokkos::view_alloc(exec, "incompressible_solver/mass_flux"), faces_),
      mass_flux_star_(Kokkos::view_alloc(exec, "incompressible_solver/mass_flux_star"), faces_),
      mass_flux_prev_(Kokkos::view_alloc(exec, "incompressible_solver/mass_flux_prev"), faces_),
      base_p_rhs_(Kokkos::view_alloc(exec, "incompressible_solver/base_p_rhs"), owned_),
      cont_check_(Kokkos::view_alloc(exec, "incompressible_solver/cont_check"), owned_),
      velocity_halo_(mesh, halo_plan, comm, options_.velocity_tag, exec),
      pressure_halo_(mesh, halo_plan, comm, options_.pressure_tag, exec),
      p_prime_halo_(mesh, halo_plan, comm, options_.pressure_correction_tag, exec),
      d_p_halo_(mesh, halo_plan, comm, options_.diffusivity_tag, exec),
      grad_p_halo_(mesh, halo_plan, comm, options_.pressure_gradient_tag, exec),
      grad_p_prime_halo_(mesh, halo_plan, comm, options_.pressure_correction_gradient_tag, exec) {
    extended_cells_ = pressure_gradient_.required_input_size();
    mpi::require(pressure_.size() >= extended_cells_,
                 "Incompressible solver: pressure field is missing boundary-face slots");
    mpi::require(velocity_.size() >= cells_,
                 "Incompressible solver: velocity field must cover owned and ghost cells");

    if (options_.convection)
        convection_.emplace(cv::ConvectionPlan<Exec, Real>{mesh, connectivity, comm, exec});

    velocity_prev_.fill_async(exec_, Storage{0});
    p_prime_.fill_async(exec_, Storage{0});
    d_p_.fill_async(exec_, Storage{0});
    grad_p_.fill_async(exec_, Storage{0});
    grad_p_prime_.fill_async(exec_, Storage{0});
    mom_r_.fill_async(exec_, SolverReal{0});

    velocity_halo_.add_field(velocity_);
    velocity_halo_.prepare();
    pressure_halo_.add_field(pressure_);
    pressure_halo_.prepare();
    p_prime_halo_.add_field(p_prime_.view());
    p_prime_halo_.prepare();
    d_p_halo_.add_field(d_p_.view());
    d_p_halo_.prepare();
    grad_p_halo_.add_field(grad_p_.view());
    grad_p_halo_.prepare();
    grad_p_prime_halo_.add_field(grad_p_prime_.view());
    grad_p_prime_halo_.prepare();

    if (options_.needs_velocity_gradients()) {
        velocity_gradient_.emplace(mesh, connectivity, geometry, options_.gradient, exec);
        mpi::require(velocity_.size() >= velocity_gradient_->required_input_size(),
                     "Incompressible solver: velocity field is missing boundary-face slots");
        grad_u_.emplace("incompressible_solver/grad_u", cells_, fields::FieldLocation::Cell, exec);
        grad_u_->fill_async(exec_, Storage{0});
    }
    if (options_.needs_velocity_gradients() || options_.reconstructs()) {
        vel_deriv_halo_.emplace(mesh, halo_plan, comm, options_.velocity_derivative_tag, exec);
        if (grad_u_) vel_deriv_halo_->add_field(grad_u_->view());
        if (options_.reconstructs()) {
            stencil_.emplace(mesh);
            if (options_.reconstruction.method == ts::ReconstructionMethod::Quadratic) {
                mpi::require(host.n_own == mesh.sizes.n_own && host.n_cells == mesh.sizes.n_cells,
                             "Incompressible solver: quadratic host and device cell counts differ");
                quadratic_.emplace(host, exec);
                for (auto& field : quadratic_->derivative_fields())
                    vel_deriv_halo_->add_field(field);
            }
            factors_.emplace("incompressible_solver/limiter", cells_, fields::FieldLocation::Cell, exec);
            factors_->fill_async(exec_, Storage{1});
            if (options_.reconstruction.cell_limiter != ts::CellLimiter::None) {
                cell_stencil_.emplace(mesh, connectivity);
                mpi::require(velocity_.size() >= cell_stencil_->required_value_entries(),
                             "Incompressible solver: velocity field is missing boundary slots for cell limiter");
                vel_deriv_halo_->add_field(factors_->view());
            }
        }
        vel_deriv_halo_->prepare();
    }

    if (options_.time_scheme != ts::TimeScheme::Steady) {
        hist_capacity_ = options_.time_scheme == ts::TimeScheme::Bdf2 ? 2 : 1;
        for (std::size_t s = 0; s < hist_capacity_; ++s) {
            u_hist_[s].emplace("incompressible_solver/u_hist", cells_, fields::FieldLocation::Cell, exec);
            u_hist_[s]->fill_async(exec_, Storage{0});
            m_hist_[s] = StorageView(Kokkos::view_alloc(exec, "incompressible_solver/m_hist"), faces_);
        }
    }
    exec_.fence("Incompressible solver: initialized");
}

template<class Exec, class Real, class Storage, class Layout>
Options SimpleSolver<Exec, Real, Storage, Layout>::checked(Options options) {
    const Real rho = static_cast<Real>(options.density);
    const Real bulk = static_cast<Real>(options.bulk_viscosity);
    const Real dt = static_cast<Real>(options.time_step);
    const Real alpha_u = static_cast<Real>(options.velocity_relaxation);
    const Real alpha_p = static_cast<Real>(options.pressure_relaxation);

    mpi::require(std::isfinite(rho) && rho > Real{0},
                 "Incompressible solver: density must be finite and positive");
    mpi::require(!options.transpose_viscous || (std::isfinite(bulk) && bulk >= Real{0}),
                 "Incompressible solver: bulk viscosity must be finite and nonnegative");
    mpi::require(options.time_scheme == ts::TimeScheme::Steady ||
                     ((options.time_scheme == ts::TimeScheme::BackwardEuler ||
                       options.time_scheme == ts::TimeScheme::Bdf2) &&
                      std::isfinite(dt) && dt > Real{0}),
                 "Incompressible solver: invalid time scheme or step size");
    mpi::require(std::isfinite(alpha_u) && alpha_u > Real{0} && alpha_u <= Real{1},
                 "Incompressible solver: velocity_relaxation must be finite and in (0, 1]");
    mpi::require(std::isfinite(alpha_p) && alpha_p > Real{0} && alpha_p <= Real{1},
                 "Incompressible solver: pressure_relaxation must be finite and in (0, 1]");
    mpi::require(options.max_iterations > 0,
                 "Incompressible solver: max_iterations must be positive");
    mpi::require(options.nonorthogonal_correctors >= 0,
                 "Incompressible solver: nonorthogonal_correctors must be nonnegative");
    mpi::require(std::isfinite(options.momentum_tolerance) && options.momentum_tolerance >= 0.0 &&
                     std::isfinite(options.continuity_tolerance) && options.continuity_tolerance >= 0.0 &&
                     std::isfinite(options.absolute_tolerance) && options.absolute_tolerance >= 0.0 &&
                     ((options.momentum_tolerance > 0.0 && options.continuity_tolerance > 0.0) ||
                      options.absolute_tolerance > 0.0),
                 "Incompressible solver: invalid stopping tolerances");
    mpi::require(options.convection_quadrature == ts::FaceQuadrature::Centroid,
                 "Incompressible solver: centroid quadrature is required for face-integrated mass fluxes");
    if (options.reconstructs()) {
        const auto& r = options.reconstruction;
        mpi::require(r.method == ts::ReconstructionMethod::Linear ||
                         r.method == ts::ReconstructionMethod::MusclKappa ||
                         r.method == ts::ReconstructionMethod::Tvd ||
                         r.method == ts::ReconstructionMethod::Quadratic,
                     "Incompressible solver: invalid reconstruction method");
        if (r.method == ts::ReconstructionMethod::MusclKappa)
            mpi::require(std::isfinite(r.kappa) && std::abs(r.kappa) <= 1.0,
                         "Incompressible solver: invalid MUSCL kappa");
        mpi::require(r.cell_limiter == ts::CellLimiter::None ||
                         r.cell_limiter == ts::CellLimiter::BarthJespersen ||
                         r.cell_limiter == ts::CellLimiter::Venkatakrishnan,
                     "Incompressible solver: invalid cell limiter");
        if (r.cell_limiter == ts::CellLimiter::Venkatakrishnan) {
            const auto eps = static_cast<Real>(r.regularization);
            mpi::require(std::isfinite(eps) && eps >= Real{0},
                         "Incompressible solver: invalid limiter regularization");
        }
    }

    auto tags = options.mpi_tags();
    for (int tag : tags)
        mpi::require(tag >= 0, "Incompressible solver: MPI tags must be nonnegative");
    std::sort(tags.begin(), tags.end());
    mpi::require(std::adjacent_find(tags.begin(), tags.end()) == tags.end(),
                 "Incompressible solver: MPI halo tags must be pairwise distinct");
    return options;
}

} // namespace krona::solvers::incompressible
