#pragma once

#include <krona/solvers/detail/field_update.hpp>
#include <krona/solvers/scalar/detail/solver_declaration.hpp>

namespace krona::solvers::scalar {

template<class Exec, class Real, class Storage, class Layout>
Solver<Exec, Real, Storage, Layout>::Solver(
    const mesh::host::MeshPart& host, Mesh mesh, mesh::device::AuxConnectivityView<Space> connectivity,
    mesh::device::AuxGeometryView<Space> geometry, mesh::host::HaloPlanView halo_plan,
    Field field, Gradient gradients, Options options, mpi::CommView comm, Exec exec)
    : exec_(exec), comm_(comm), options_(checked(std::move(options))), field_(field),
      owned_(static_cast<std::size_t>(mesh.sizes.n_own)), sources_(mesh, exec), temporal_(owned_, exec),
      assembly_(host, comm, exec), matrix_(assembly_.pattern()),
      rhs_(matrix_.distribution()), solution_(matrix_.distribution()), linear_(matrix_, options_.linear),
      status_(exec), field_halo_(mesh, halo_plan, comm, options_.field_tag, exec),
      gradient_(mesh, connectivity, geometry, options_.gradient, exec), gradients_(gradients),
      derivative_halo_(mesh, halo_plan, comm, options_.gradient_tag, exec) {
    solvers::detail::validate_fields<Exec>(field_, gradients_, gradient_.required_input_size());
    Kokkos::deep_copy(exec, gradients_.kokkos_view(), Storage{0});
    const std::size_t cells = static_cast<std::size_t>(mesh.sizes.n_cells);
    if (options_.convection) {
        cv::ConvectionPlan<Exec, Real> plan{mesh, connectivity, comm, exec};
        if (options_.convection_quadrature == fq::Scheme::Gauss) {
            mpi::require(host.n_faces == mesh.sizes.n_faces, "Scalar solver: quadrature mesh face counts differ");
            const fq::FaceQuadratureStorage storage(fq::build_face_quadrature(host), exec);
            convection_.template emplace<GaussConvection>(std::move(plan), storage.view(mesh.geometry));
        } else {
            convection_.template emplace<CentroidConvection>(std::move(plan));
        }
    }
    if (options_.diffusion)
        diffusion_.emplace(df::DiffusionPlan<Exec, Real>{mesh, connectivity, geometry, comm, exec,
                                                         options_.diffusion_geometry});

    field_halo_.add_field(field_);
    field_halo_.prepare();

    if (options_.deferred()) base_rhs_ = decltype(base_rhs_)("scalar_solver/base_rhs", owned_);
    derivative_halo_.add_field(gradients_);
    
    if (options_.reconstructs()) {
        stencil_.emplace(mesh);
        if (options_.reconstruction.method == rec::Method::Quadratic) {
            mpi::require(host.n_own == mesh.sizes.n_own && host.n_cells == mesh.sizes.n_cells,
                         "Scalar solver: quadratic host and device cell counts differ");
            quadratic_.emplace(host, exec);
            derivative_halo_.add_field(quadratic_->derivative_fields()[0]);
        }
        factors_.emplace("scalar_solver/limiter", cells, fields::FieldLocation::Cell, exec);
        factors_->fill_async(exec, Storage{1});
        if (options_.reconstruction.cell_limiter != rec::CellLimiter::None) {
            cell_stencil_.emplace(mesh, connectivity);
            mpi::require(field_.size() >= cell_stencil_->required_value_entries(),
                         "Scalar solver: missing boundary slots for cell limiter");
            derivative_halo_.add_field(factors_->view());
        }
    }
    derivative_halo_.prepare();

    if (options_.time_scheme != nt::Scheme::Steady) {
        history_.emplace(owned_, exec, options_.time_scheme == nt::Scheme::Bdf2 ? 2 : 1);
        mass_values_ = decltype(mass_values_)("scalar_solver/mass", owned_);
    }
}

template<class Exec, class Real, class Storage, class Layout>
Options Solver<Exec, Real, Storage, Layout>::checked(Options options) {
    const Real dt = static_cast<Real>(options.time_step);
    const Real relaxation = static_cast<Real>(options.outer.relaxation);
    mpi::require(options.time_scheme == nt::Scheme::Steady
                     ? options.convection || options.diffusion
                     : (options.time_scheme == nt::Scheme::BackwardEuler ||
                        options.time_scheme == nt::Scheme::Bdf2) && std::isfinite(dt) && dt > Real{0},
                 "Scalar solver: invalid time scheme or step size");
    mpi::require(options.outer.iterations > 0 && std::isfinite(relaxation) &&
                     relaxation > Real{0} && relaxation <= Real{1},
                 "Scalar solver: invalid outer iteration controls");
    mpi::require(!options.nonorthogonal_correction || options.diffusion,
                 "Scalar solver: nonorthogonal correction requires diffusion");
    mpi::require(options.convection_quadrature == fq::Scheme::Centroid ||
                 (options.convection && options.convection_quadrature == fq::Scheme::Gauss),
                 "Scalar solver: invalid convection quadrature");
    if (options.reconstructs()) {
        const auto& reconstruction = options.reconstruction;
        mpi::require(reconstruction.method == rec::Method::Linear ||
                     reconstruction.method == rec::Method::MusclKappa ||
                     reconstruction.method == rec::Method::Tvd ||
                     reconstruction.method == rec::Method::Quadratic,
                     "Scalar solver: invalid reconstruction method");
        if (reconstruction.method == rec::Method::MusclKappa)
            mpi::require(std::abs(reconstruction.kappa) <= 1, "Scalar solver: invalid MUSCL kappa");
        mpi::require(reconstruction.cell_limiter == rec::CellLimiter::None ||
                     reconstruction.cell_limiter == rec::CellLimiter::BarthJespersen ||
                     reconstruction.cell_limiter == rec::CellLimiter::Venkatakrishnan,
                     "Scalar solver: invalid cell limiter");
        if (reconstruction.cell_limiter == rec::CellLimiter::Venkatakrishnan) {
            const auto epsilon = static_cast<Real>(reconstruction.regularization);
            mpi::require(std::isfinite(epsilon) && epsilon >= Real{0},
                         "Scalar solver: invalid limiter regularization");
        }
    }
    return options;
}

} // namespace krona::solvers::scalar
