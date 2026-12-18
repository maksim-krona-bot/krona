namespace krona::solvers::flow {
namespace ct = transport::compressible;

template<class Exec, class Real, class Properties, class EOS, class Storage>
Solver<Exec, Real, Properties, EOS, Storage>::Solver(
    const mesh::host::MeshPart& host, Mesh mesh, Connectivity connectivity, Geometry geometry,
    mesh::host::HaloPlanView halo_plan, ConservativePack conserved, PrimitivePack primitives,
    std::optional<GradientPack> gradients, EOS eos, Properties properties, Options options,
    mpi::CommView comm, Exec exec)
    : exec_(exec), options_(checked(std::move(options))), mesh_(mesh), connectivity_(connectivity),
      conserved_(conserved), field_(primitives), eos_(eos), properties_(properties),
      euler_(eu::EulerPlan<Exec, Real>{host, mesh, connectivity, comm, exec},
             eu::Thermodynamics<EOS>{eos}, detail::make_numerical_flux<Real>(options_.flux, eos)),
      stencil_(mesh), cell_stencil_(mesh, connectivity), assembly_(host, comm, exec), matrix_(assembly_.pattern(), 5),
      rhs_(matrix_.distribution()), increment_(matrix_.distribution()), linear_(matrix_, options_.linear),
      residual_("flow_solver/residual", static_cast<std::size_t>(mesh.sizes.n_own), fields::FieldLocation::OwnCell, exec),
      status_(exec), temporal_status_(exec), temporal_(static_cast<std::size_t>(mesh.sizes.n_own), exec),
      gradients_(gradients), field_halo_(mesh, halo_plan, comm, options_.field_tag, exec) {
    const std::size_t owned = static_cast<std::size_t>(mesh.sizes.n_own);
    if (options_.time) {
        const std::size_t layers = options_.time->scheme == ct::TimeScheme::Bdf2 ? 2 : 1;
        history_.emplace(owned, exec, layers);
    }
    const std::size_t cells = static_cast<std::size_t>(mesh.sizes.n_cells);
    mpi::require(conserved_.size() == owned, "Flow: conservative state must contain exactly the owned cells");
    transport::detail::validate_pack<Exec, 5, true>(conserved_, owned);
    transport::detail::validate_pack<Exec, 5, true>(field_, cells);
    transport::detail::reject_exact_alias(conserved_, field_);
    field_halo_.add_pack(field_);
    field_halo_.prepare();

    if (options_.quadrature == ct::FaceQuadrature::Gauss) {
        mpi::require(host.n_faces == mesh.sizes.n_faces, "Flow: quadrature mesh face counts differ");
        const fq::FaceQuadratureStorage storage(fq::build_face_quadrature(host), exec_);
        quadrature_.emplace(storage.view(mesh.geometry));
    }

    if (options_.viscous_enabled) {
        const auto cv = static_cast<Real>(eos_.cv());
        mpi::require(std::isfinite(cv) && cv > Real{0}, "Flow: heat capacity must be finite and positive");
        viscous_.emplace(euler_.plan(), properties_, eos_, static_cast<Real>(options_.bulk_viscosity));
        viscous_status_.emplace(exec_);
    }

    if (options_.needs_gradients()) {
        mpi::require(gradients_.has_value(), "Flow: missing primitive gradient fields");
        transport::detail::validate_pack<Exec, 15, true>(*gradients_, cells);
        transport::detail::reject_exact_alias(field_, *gradients_);
        transport::detail::reject_exact_alias(conserved_, *gradients_);
        gradient_.emplace(mesh_, connectivity_, geometry, options_.gradient, exec_);
        mpi::require(field_.size() >= gradient_->required_input_size(), "Flow: missing primitive boundary slots");
    }
    if (options_.needs_boundary_samples())
        boundary_status_.emplace(exec_);

    if (options_.reconstruction.method == ct::ReconstructionMethod::Quadratic)
        quadratic_.emplace(host, exec_);

    if (gradient_ || quadratic_) {
        gradient_halo_.emplace(mesh_, halo_plan, comm, options_.gradient_tag, exec_);
        if (gradient_)
            gradient_halo_->add_pack(*gradients_);
        if (quadratic_)
            for (const auto& field : quadratic_->derivative_fields())
                gradient_halo_->add_field(field);
        if (options_.reconstruction.cell_limiter == ct::CellLimiter::BarthJespersen) {
            mpi::require(field_.size() >= cell_stencil_.required_value_entries(),
                         "Flow: missing primitive boundary slots for the cell limiter");
            factors_.emplace("flow_solver/limiter", cells, fields::FieldLocation::Cell, exec_);
            gradient_halo_->add_field(factors_->view());
        }
        gradient_halo_->prepare();
    }
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
Options Solver<Exec, Real, Properties, EOS, Storage>::checked(Options options) {
    const auto& control = options.pseudo_time;
    constexpr double limit = static_cast<double>(std::numeric_limits<Real>::max());
    const auto positive_real = [](double value) {
        return value > 0 && value <= limit && static_cast<Real>(value) > Real{0};
    };
    mpi::require(positive_real(control.cfl) && positive_real(control.relaxation) && control.relaxation <= 1,
                 "Flow: require representable CFL > 0 and relaxation in (0, 1]");
    mpi::require(control.maximum_iterations > 0 && std::isfinite(control.absolute_tolerance) &&
                 control.absolute_tolerance >= 0 && control.relative_tolerance >= 0 &&
                 control.relative_tolerance < 1 && (control.absolute_tolerance > 0 || control.relative_tolerance > 0),
                 "Flow: invalid residual tolerance or update limit");
    mpi::require(!options.viscous_enabled || (options.bulk_viscosity >= 0 && options.bulk_viscosity <= limit),
                 "Flow: bulk viscosity must be finite, nonnegative and representable");

    const auto flux = options.flux;
    mpi::require(flux == ct::Flux::Hllc || flux == ct::Flux::Hll || flux == ct::Flux::Rusanov || flux == ct::Flux::Roe,
                 "Flow: unknown numerical flux");
    mpi::require(options.quadrature == ct::FaceQuadrature::Centroid || options.quadrature == ct::FaceQuadrature::Gauss,
                 "Flow: unknown inviscid face quadrature");
    const auto& reconstruction = options.reconstruction;
    using Method = ct::ReconstructionMethod;
    mpi::require(reconstruction.method == Method::FirstOrder || reconstruction.method == Method::Linear ||
                 reconstruction.method == Method::MusclKappa || reconstruction.method == Method::Tvd ||
                 reconstruction.method == Method::Quadratic,
                 "Flow: unknown reconstruction");
    const auto limiter = reconstruction.cell_limiter;
    mpi::require(limiter == ct::CellLimiter::None ||
                (limiter == ct::CellLimiter::BarthJespersen && reconstruction.reconstructs()),
                "Flow: invalid cell limiter for the reconstruction");
    if (reconstruction.method == Method::MusclKappa)
        mpi::require(std::abs(reconstruction.kappa) <= 1, "Flow: MUSCL kappa must be in [-1, 1]");
    if (reconstruction.method == Method::Tvd)
        mpi::require(reconstruction.tvd_limiter >= ct::RatioLimiter::Minmod &&
                     reconstruction.tvd_limiter <= ct::RatioLimiter::Koren, "Flow: unknown TVD limiter");
    if (options.time) {
        const auto scheme = options.time->scheme;
        mpi::require(scheme == ct::TimeScheme::BackwardEuler || scheme == ct::TimeScheme::Bdf2,
                     "Flow: transient options require backward_euler or bdf2");
        const double dt = options.time->dt;
        mpi::require(std::isfinite(dt) && dt > 0 && dt <= std::numeric_limits<TemporalReal>::max(),
                     "Flow: physical dt must be finite, positive and representable");
        const auto step = static_cast<TemporalReal>(dt);
        if (scheme == ct::TimeScheme::Bdf2) (void)nt::Bdf2{}.coefficients(step);
        else (void)nt::BackwardEuler{}.coefficients(step);
    }
    return options;
}

} // namespace krona::solvers::flow