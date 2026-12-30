#pragma once

#include <krona/solvers/scalar/solver.hpp>
#include <krona/solvers/turbulence/detail/kernels.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/diffusion/extended_coefficient.hpp>
#include <krona/transport/diffusion/sum_coefficient.hpp>

#include <algorithm>
#include <vector>

namespace krona::solvers::turbulence {

/// @brief Controls for one scalar equation coupled to the flow.
struct Options {
    scalar::Options scalar;                                                     ///< Linear solve, discretization, time and relaxation.
    AccumulationReal relative_tolerance = static_cast<AccumulationReal>(1.e-6); ///< Fraction of the largest residual in this solve.
    AccumulationReal absolute_tolerance = 0;                                    ///< Absolute tolerance in integrated source units.

    /// @brief Defaults to steady flow with dedicated halo tags.
    Options() {
        scalar.time_scheme = transport::scalar::TimeScheme::Steady;
        scalar.linear.method = "FGMRES";
        scalar.linear.preconditioner = "RELAXATION";
        scalar.field_tag = 111;
        scalar.gradient_tag = 112;
    }
};

/// @brief One constant-density SA-neg equation with its own field and accepted history.
/// @tparam Exec Execution space shared with the flow solver.
/// @tparam Real Arithmetic type used to evaluate SA.
/// @tparam Storage Precision of nu_tilde and its gradient.
/// @tparam Viscosity Device reader of molecular dynamic viscosity by extended cell index.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal, class Storage = StorageReal,
         class Viscosity = transport::UniformCoefficient<Real>>
class SpalartAllmaras {
    using Space = typename Exec::memory_space;
    using Mesh = mesh::device::MeshView<Space>;
    using Geometry = mesh::device::AuxGeometryView<Space>;
    using Model = transport::turbulence::SpalartAllmarasNegative<Real>;
    using Group = transport::turbulence::DiagnosticGroup<Model>;
    using Solver = scalar::Solver<Exec, Real, Storage>;
    using Scheme = transport::scalar::TimeScheme;
    using Coefficient = fields::FieldStorage<Real, 1, Exec>;

public:
    /// @brief Allocates reusable fields and the scalar system on the flow mesh.
    /// @param host,mesh Host partition and matching device view.
    /// @param connectivity,geometry Cell faces and geometry with wall distances.
    /// @param halo_plan Same peer ranges as the flow.
    /// @param molecular Dynamic molecular viscosity, including ghost and boundary values.
    /// @param options Controls for this equation.
    /// @param comm,exec Communicator and execution instance shared with the flow.
    SpalartAllmaras(const mesh::host::MeshPart& host, Mesh mesh, mesh::device::AuxConnectivityView<Space> connectivity,
                    Geometry geometry, mesh::host::HaloPlanView halo_plan, Viscosity molecular, Options options,
                    mpi::CommView comm, Exec exec = {})
        : exec_(exec), comm_(comm), mesh_(mesh), geometry_(geometry), molecular_(molecular), options_(checked(std::move(options))),
          q_("nu_tilde", size(), fields::FieldLocation::CellExtnd, exec),
          gradient_("grad_nu_tilde", size(), fields::FieldLocation::CellExtnd, exec),
          eddy_("mu_t", size(), fields::FieldLocation::CellExtnd, exec),
          gamma_("sa/diffusion", size(), fields::FieldLocation::CellExtnd, exec),
          solver_(host, mesh, connectivity, geometry, halo_plan, q_.view(), gradient_.view(), options_.scalar, comm, exec),
          status_(exec) {
        mpi::require(geometry.has_wall_dist() && geometry.cell_wall_dist.extent(0) >= static_cast<std::size_t>(mesh.sizes.n_cells),
                     "SA: attach wall distance before building the equation");
        transport::detail::validate_provider<Exec>(molecular_, size());
        q_.fill_async(exec_, Storage{0});
    }

    /// @brief Returns the controls used to build the scalar system.
    /// @return Settings for compatibility checks with the flow.
    [[nodiscard]] const Options& options() const noexcept { return options_; }

    /// @brief Gives access to the signed working variable.
    /// @return Writable field. Set the owned values before the first solve.
    [[nodiscard]] auto variable() noexcept { return q_.view(); }

    /// @brief Returns the latest gradient of nu_tilde.
    /// @return Read-only extended gradient.
    [[nodiscard]] auto gradient() const noexcept { return gradient_.view(); }

    /// @brief Gives the extra dynamic viscosity for output.
    /// @return Extended field after the first coefficient update.
    [[nodiscard]] auto eddy_viscosity() const noexcept { return eddy_.view(); }

    /// @brief Returns the nonlinear updates since the last begin call.
    /// @return One record per flow iteration in the same order.
    [[nodiscard]] const auto& history() const noexcept { return records_; }

    /// @brief Returns the molecular and eddy contributions as one face law.
    /// @return Provider that sees each update through borrowed views.
    [[nodiscard]] auto viscosity() const {
        return transport::SumCoefficient{faces(molecular_), faces(eddy_.view().component(0))};
    }

    /// @brief Prepares the first viscosity for a steady solve or a new time level.
    /// @tparam Boundary Scalar view of the flow patches.
    /// @param boundary,mesh,comm,exec Conditions, mesh, communicator and execution instance used by the flow.
    /// @param density Uniform density used by the mass flux.
    /// @param current,time Accepted and trial physical times.
    /// @param steps Number of time levels already accepted by the flow.
    template<class Boundary>
    void begin(const Boundary& boundary, const Mesh& mesh, 
               mpi::CommView comm, const Exec& exec, Real density,
               Real current, Real time, std::size_t steps) {
        transport::detail::validate_boundary_mesh(mesh_, boundary, "SA: boundary belongs to a different mesh");
        mpi::require(comm.native() == comm_.native(), "SA: use the flow communicator");
        mpi::require(exec == exec_ && mesh.geometry.cell_volume.data() == mesh_.geometry.cell_volume.data() &&
                     boundary.required_field_size() == size(), "SA: use the same mesh and execution instance as the flow");
        mpi::require(steps == accepted_, "SA: accepted history is out of sync with the flow");
        mpi::require(std::isfinite(density) && density > 0 && (!initialized_ || density_ == density),
                     "SA: expected a positive constant density");
        density_ = density;
        if (!initialized_ && options_.scalar.time_scheme != Scheme::Steady)
            solver_.initialize_history(mass(), current);
        initialized_ = true;
        mpi::require(solver_.next_time() == time, "SA: trial time differs from the flow");
        records_.clear();
        reference_ = 0;
        solver_.synchronize(boundary, boundary::scalar::NoFluxLaw{}, time);
        update_coefficients();
    }

    /// @brief Takes one relaxed increment using the latest corrected flow.
    /// @tparam Boundary,Flux,Gradient Scalar conditions, integrated mass flux and velocity gradient.
    /// @param boundary,flux,du Inputs for this trial.
    /// @return True when the pre-update residual meets this equation's tolerance.
    template<class Boundary, class Flux, class Gradient>
    bool iterate(const Boundary& boundary, Flux flux, Gradient du) {
        status_.begin_async();
        const auto source = detail::Source{density_, molecular_, geometry_.cell_wall_dist, du, q_.view(),
                                           gradient_.view(), status_.template device_flags<Group>(exec_)};
        const auto law = transport::IsotropicDiffusion{faces(gamma_.view().component(0))};
        const auto record = options_.scalar.time_scheme == Scheme::Steady
            ? solver_.iterate_steady(boundary, flux, law, source)
            : solver_.iterate_transient(boundary, flux, law, mass(), source);
        (void)status_.check();
        update_coefficients();
        records_.push_back(record);
        reference_ = std::max(reference_, record.residual);
        return record.residual <= std::max(options_.absolute_tolerance, options_.relative_tolerance * reference_);
    }

    /// @brief Saves a single time level after all the flow iterations have finished.
    void accept_step() {
        solver_.accept_step();
        ++accepted_;
    }

private:
    Exec exec_;                                          ///< Shared execution instance.
    mpi::CommView comm_;                                 ///< Communicator shared with the flow.
    Mesh mesh_;                                          ///< Borrowed cell volumes and mesh sizes.
    Geometry geometry_;                                  ///< Borrowed wall distances.
    Viscosity molecular_;                                ///< Dynamic molecular viscosity.
    Options options_;                                    ///< Controls fixed at construction.
    fields::FieldStorage<Storage, 1, Exec> q_;           ///< Signed nu_tilde.
    fields::FieldStorage<Storage, 3, Exec> gradient_;    ///< Derivatives of nu_tilde.
    Coefficient eddy_;                                   ///< Dynamic eddy viscosity.
    Coefficient gamma_;                                  ///< Dynamic diffusion for SA.
    Solver solver_;                                      ///< Scalar system, exchanges and accepted fields.
    diagnostics::Status<Exec, Group> status_;            ///< SA input and coefficient checks.
    std::vector<scalar::IterationResult<Real>> records_; ///< Current solve only.
    AccumulationReal reference_ = 0;                     ///< Largest residual in this solve.
    Real density_ = 0;                                   ///< Density shared with the flow.
    std::size_t accepted_ = 0;                           ///< Number of accepted steps.
    bool initialized_ = false;                           ///< Whether the initial field has been recorded.

    /// @brief Checks the transport and stopping controls.
    /// @param options Caller settings.
    /// @return Checked controls.
    static Options checked(Options options) {
        mpi::require(options.scalar.field_tag >= 0 && options.scalar.gradient_tag >= 0 &&
                     options.scalar.field_tag != options.scalar.gradient_tag, "SA: use distinct nonnegative MPI tags");
        mpi::require(options.scalar.convection && options.scalar.diffusion &&
                     options.scalar.convection_quadrature == transport::scalar::FaceQuadrature::Centroid,
                     "SA: use convection and diffusion with one integrated mass flux per face");
        mpi::require(std::isfinite(options.relative_tolerance) && options.relative_tolerance >= 0 &&
                     std::isfinite(options.absolute_tolerance) && options.absolute_tolerance >= 0,
                     "SA: tolerances must be finite and nonnegative");
        return options;
    }

    /// @brief Counts cells, ghosts and boundary slots.
    /// @return Total number of entries in each field.
    std::size_t size() const {
        return static_cast<std::size_t>(mesh_.sizes.n_cells) +
               static_cast<std::size_t>(mesh_.sizes.n_faces - mesh_.sizes.n_inner_faces);
    }

    /// @brief Builds the cell mass provider for the transient operator.
    /// @return Integrated mass using the constant flow density.
    auto mass() const { return transport::transient::DensityVolumeMass{mesh_.geometry.cell_volume, density_}; }

    /// @brief Uses the same interpolation for all three coefficients.
    /// @tparam Reader Device reader of the extended field.
    /// @param reader Field or molecular viscosity provider.
    /// @return Face coefficient with direct boundary sampling.
    template<class Reader>
    auto faces(Reader reader) const {
        return transport::ExtendedCoefficient{reader, mesh_.sizes.n_cells, mesh_.sizes.n_inner_faces};
    }

    /// @brief Refreshes all coefficients from the same extended field after each update.
    void update_coefficients() {
        status_.begin_async();
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for("sa/update_coefficients", Policy(exec_, 0, size()),
            detail::UpdateCoefficients{density_, molecular_, q_.view(), eddy_.view(), gamma_.view(),
                                       status_.template device_flags<Group>(exec_)});
        (void)status_.check();
    }
};

} // namespace krona::solvers::turbulence
