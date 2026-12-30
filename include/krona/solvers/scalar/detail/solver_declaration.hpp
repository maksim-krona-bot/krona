#pragma once

#include <krona/boundary/scalar/diagnostic_group.hpp>
#include <krona/boundary/scalar/manager.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/numerics/face_quadrature.hpp>
#include <krona/numerics/gradient/gradient_operator.hpp>
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/time/derivative.hpp>
#include <krona/solvers/detail/delta_update.hpp>
#include <krona/solvers/scalar/detail/kernels.hpp>
#include <krona/solvers/scalar/detail/quadratic.hpp>
#include <krona/solvers/scalar/options.hpp>
#include <krona/solvers/scalar/result.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/scalar/convection/operator.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/transport/transient/accepted_history.hpp>
#include <krona/transport/transient/detail/validation.hpp>
#include <krona/transport/transient/operator.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <variant>

namespace krona::solvers::scalar {

namespace ts = transport::scalar;
namespace cv = ts::convection;
namespace df = ts::diffusion;
namespace tt = transport::transient;
namespace gr = numerics::gradient;
namespace rec = numerics::reconstruction;
namespace nt = numerics::time;
namespace bc = boundary::scalar;
namespace fq = numerics::face_quadrature;

/// @brief Solves one implicit finite-volume scalar equation and writes the borrowed field in place.
/// @tparam Exec Execution space shared by the mesh, boundary manager and solve.
/// @tparam Real Arithmetic type used by the transport and time operators.
/// @tparam Storage Value type of the scalar and its reconstruction fields.
/// @tparam Layout Layout of the borrowed scalar FieldView.
/// @details Owns the matrix, linear solver, halo buffers, reconstruction workspace and
/// accepted time levels. Keep the mesh storage, communicator and both field allocations alive
/// for this object's lifetime. Call setup and solve methods in the same order on all ranks.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal, class Storage = StorageReal, class Layout = Kokkos::LayoutLeft>
class Solver {
    using Space = typename Exec::memory_space;                                  ///< Memory space of the mesh and scalar fields.
    using Mesh = mesh::device::MeshView<Space>;                                 ///< Borrowed device mesh for the local partition.
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;   ///< Range policy for kernels over owned cells.
    using Matrix = linalg::CsrMatrix<SolverReal, Exec>;                         ///< Sparse matrix storing the frozen scalar system.

public:
    using Field = fields::FieldView<Storage, 1, Space, Layout>;                 ///< Writable scalar field in local mesh order.
    using Gradient = fields::FieldView<Storage, 3, Space, Layout>;              ///< Borrowed Cartesian derivatives.

    /// @brief Builds the reusable system and binds the writable scalar field.
    /// @param host Partition used to build the matrix graph in local cell order.
    /// @param mesh Device mesh for the same partition, with cell/face geometry and halo maps.
    /// @param connectivity Device cell-to-face incidence.
    /// @param geometry Auxiliary metrics required by the selected gradient or diffusion options.
    /// @param halo_plan Host peer ranges associated with the mesh's halo maps.
    /// @param field Writable scalar with owned, ghost and boundary entries.
    /// @param gradients Independent extended gradient initialized to zero by the solver.
    /// @param options Numerical controls and halo tags. Peers must agree on both tags.
    /// @param comm Communicator of the partition.
    /// @param exec Execution instance that will also be used by the boundary manager.
    Solver(const mesh::host::MeshPart& host, Mesh mesh, mesh::device::AuxConnectivityView<Space> connectivity,
           mesh::device::AuxGeometryView<Space> geometry, mesh::host::HaloPlanView halo_plan,
           Field field, Gradient gradients, Options options, mpi::CommView comm, Exec exec = {});

    /// @brief The linear solver borrows the matrix, so this object cannot be copied or moved.
    Solver(const Solver&) = delete;
    /// @brief Copy assignment is disabled because the linear solver borrows the matrix.
    Solver& operator=(const Solver&) = delete;
    /// @brief Moving would break the linear solver's reference to the matrix.
    Solver(Solver&&) = delete;
    /// @brief Move assignment is disabled because the linear solver borrows the matrix.
    Solver& operator=(Solver&&) = delete;

    /// @brief Reports the degree of the quadratic reconstruction stencils.
    /// @return Local owned-cell counts of constant, linear and quadratic fits, in that order.
    [[nodiscard]] std::array<std::size_t, 3> quadratic_degree_counts() const noexcept {
        return quadratic_ ? quadratic_->degree_counts() : std::array<std::size_t, 3>{};
    }

    /// @brief Returns the time at which the next step will evaluate providers and boundary profiles.
    /// @return Zero for a steady solve, or the absolute time of the next transient step.
    [[nodiscard]] Real next_time() const {
        if (options_.time_scheme == nt::Scheme::Steady) return Real{0};
        mpi::require(accepted_steps_ < std::numeric_limits<std::size_t>::max(),
                     "Scalar solver: step counter exhausted");
        const Real next = initial_time_ + static_cast<Real>(accepted_steps_ + 1) * static_cast<Real>(options_.time_step);
        mpi::require(std::isfinite(next) && next > time_, "Scalar solver: time cannot advance");
        return next;
    }

    /// @brief Records the initial scalar and integrated cell masses for a transient run.
    /// @tparam Mass Device-callable cell mass provider.
    /// @param mass Device-callable provider of initial rho*V at each owned cell.
    /// @param initial_time Physical time of the initial field.
    /// The caller initializes the owned scalar values before calling this method.
    template<class Mass>
    void initialize_history(const Mass& mass, Real initial_time = Real{0}) {
        mpi::require(history_ && history_->size() == 0, "Scalar solver: expected uninitialized transient history");
        mpi::require(std::isfinite(initial_time), "Scalar solver: initial time must be finite");
        sample_mass(mass);
        history_->accept_step_async(field_.component(0), mass_values_);
        exec_.fence("scalar solver: initial history ready");
        initial_time_ = time_ = initial_time;
    }

    /// @brief Collectively solves the steady equation and fills the owned field.
    /// @details Returns current values and gradients on owned cells, ghosts and boundary faces.
    /// @tparam Boundary Finalized scalar boundary manager or projected view.
    /// @tparam Flux Callable returning the integrated face mass flow rate.
    /// @tparam Law Diffusion coefficient law.
    /// @tparam Inflow Device policy supplying incoming scalar values from the boundary condition.
    /// @tparam Source Callable returning source density for an owned cell.
    /// @param boundary Finalized scalar boundary manager or projected view for this mesh and execution instance.
    /// @param flux Provider of the signed mass flow rate already integrated over each face.
    /// @param law Isotropic diffusion law with a face coefficient provider.
    /// @param inflow Policy evaluated only on incoming convective fluxes.
    /// @param source Device-callable provider of source density per owned cell.
    /// @return Evaluation time and the linear iteration count for each outer update.
    template<class Boundary, class Flux, class Law, class Source = transport::balance::UniformSource<Real>,
             class Inflow = cv::FixedValueInflow>
    [[nodiscard]] StepResult<Real> solve_steady(const Boundary& boundary, const Flux& flux,
                                                const Law& law, const Source& source = {}, const Inflow& inflow = {}) {
        mpi::require(!history_, "Scalar solver: solve_steady requires the steady time scheme");
        assemble_base_system(boundary, flux, law, source, inflow, Real{0}, [](const auto&) {});
        auto result = solve_updates(boundary, flux, law, Real{0});
        exec_.fence("scalar solver: steady solution ready");
        return result;
    }

    /// @brief Collectively advances one fixed step and stores the accepted owned state.
    /// @details Returns current values and gradients on owned cells, ghosts and boundary faces.
    /// @tparam Boundary Finalized scalar boundary manager or projected view.
    /// @tparam Flux Callable returning the integrated face mass flow rate.
    /// @tparam Law Diffusion coefficient law.
    /// @tparam Mass Callable returning integrated cell mass for an owned cell.
    /// @tparam Inflow Device policy supplying incoming scalar values from the boundary condition.
    /// @tparam Source Callable returning source density for an owned cell.
    /// @param boundary Finalized scalar boundary manager or projected view for this mesh and execution instance.
    /// @param flux Face mass flow rate provider for next_time().
    /// @param law Isotropic diffusion law for next_time().
    /// @param mass Provider of integrated cell mass at next_time(). Accepted masses are kept with their scalars.
    /// @param inflow Policy evaluated only on incoming convective fluxes.
    /// @param source Device-callable source density for next_time().
    /// @return Accepted time and the linear iteration count for each outer update.
    template<class Boundary, class Flux, class Law, class Mass, class Source = transport::balance::UniformSource<Real>,
             class Inflow = cv::FixedValueInflow>
    [[nodiscard]] StepResult<Real> advance(const Boundary& boundary, const Flux& flux, const Law& law,
                                           const Mass& mass, const Source& source = {}, const Inflow& inflow = {}) {
        mpi::require(history_ && history_->size() != 0, "Scalar solver: initialize transient history before advancing");
        mpi::require(!pending_step_, "Scalar solver: accept the nonlinear step before calling advance");
        const Real next = next_time();
        sample_mass(mass);
        assemble_base_system(boundary, flux, law, source, inflow, next, [&](const auto& target) {
            add_time_term<false>(target);
        });
        auto result = solve_updates(boundary, flux, law, next);
        pending_step_ = true;
        accept_step();
        return result;
    }

    /// @brief Exchanges the initial field and fills its gradients and boundary slots.
    /// @details Use this before another equation reads the scalar for the first time.
    /// @tparam Boundary Scalar manager or projected view.
    /// @tparam Law Diffusion law for any prescribed flux.
    /// @param boundary,law Conditions and coefficients for the current field.
    /// @param time Time at which to sample profiles.
    template<class Boundary, class Law>
    void synchronize(const Boundary& boundary, const Law& law, Real time = Real{0}) {
        mpi::require(boundary.execution_space() == exec_, "Scalar solver: boundary uses another execution instance");
        refresh_fields(boundary, law, time);
    }

    /// @brief Rebuilds the steady equation and applies one relaxed increment.
    /// @tparam Boundary,Flux,Law Scalar boundary view, face flux and diffusion law.
    /// @tparam Source Device provider returning a LinearizedSource at the current field.
    /// @tparam Constraint Device function returning the allowed value after relaxation.
    /// @tparam Inflow Policy for incoming convective fluxes.
    /// @param boundary,flux,law Boundary data and face coefficients for this iteration.
    /// @param source Reads the current unknown and its gradient by cell index.
    /// @param constrain Receives the cell index, old value and proposed value.
    /// @param inflow Supplies boundary values on inflow faces.
    /// @return Residual before the update and the linear iteration count.
    template<class Boundary, class Flux, class Law, class Source,
             class Constraint = solvers::detail::Unconstrained, class Inflow = cv::FixedValueInflow>
    [[nodiscard]] IterationResult<Real> iterate_steady(const Boundary& boundary, const Flux& flux, const Law& law,
                                                       const Source& source, const Constraint& constrain = {},
                                                       const Inflow& inflow = {}) {
        mpi::require(!history_, "Scalar solver: iterate_steady requires the steady time scheme");
        return iterate(boundary, flux, law, source, constrain, inflow, Real{0});
    }

    /// @brief Improves the trial field at next_time() without changing the accepted history.
    /// @tparam Boundary,Flux,Law Scalar boundary view, face flux and diffusion law.
    /// @tparam Mass Provider of integrated cell mass at the trial time.
    /// @tparam Source Device provider returning a LinearizedSource at the current field.
    /// @tparam Constraint Device function returning the allowed value after relaxation.
    /// @tparam Inflow Policy for incoming convective fluxes.
    /// @param boundary,flux,law Boundary data and face coefficients for this iteration.
    /// @param mass Trial mass. The solver keeps a copy until the next iteration or acceptance.
    /// @param source Reads the current unknown and its gradient by cell index.
    /// @param constrain Receives the cell index, old value and proposed value.
    /// @param inflow Supplies boundary values on inflow faces.
    /// @return Trial time, residual before the update and linear iteration count.
    template<class Boundary, class Flux, class Law, class Mass, class Source,
             class Constraint = solvers::detail::Unconstrained, class Inflow = cv::FixedValueInflow>
    [[nodiscard]] IterationResult<Real> iterate_transient(const Boundary& boundary, const Flux& flux, const Law& law,
                                                          const Mass& mass, const Source& source,
                                                          const Constraint& constrain = {}, const Inflow& inflow = {}) {
        mpi::require(history_ && history_->size() != 0, "Scalar solver: initialize history before iterating");
        const Real next = next_time();
        sample_mass(mass);
        auto result = iterate(boundary, flux, law, source, constrain, inflow, next);
        pending_step_ = true;
        return result;
    }

    /// @brief Saves the latest trial field and its mass as one physical time level.
    void accept_step() {
        mpi::require(pending_step_, "Scalar solver: no trial step to accept");
        const Real next = next_time();
        history_->accept_step_async(field_.component(0), mass_values_);
        exec_.fence("scalar solver: accepted step ready");
        ++accepted_steps_;
        time_ = next;
        pending_step_ = false;
    }

private:
    /// @brief Convection operator for a face-centre integration rule.
    using CentroidConvection = cv::ConvectionOperator<Exec, Real>;
    /// @brief Convection operator with prepared Gauss face points.
    using GaussConvection = cv::ConvectionOperator<Exec, Real, fq::PreparedRule<Space>>;

    Exec exec_;                                                          ///< Instance shared by the operators, halo exchanges and boundary manager.
    mpi::CommView comm_;                                                 ///< Ranks that share this equation.
    Options options_;                                                    ///< Numerical controls fixed at construction.
    Field field_;                                                        ///< Borrowed scalar with owned, ghost and boundary entries.
    std::size_t owned_;                                                  ///< Number of owned cells.

    transport::balance::SourceOperator<Exec, Real> sources_;             ///< Integrates the source over owned cells.
    tt::TransientOperator<Exec, Real> temporal_;                         ///< Adds the diagonal and RHS of the time derivative.
    linalg::FaceAssemblyPlan<Exec> assembly_;                            ///< Maps cell and face contributions to matrix entries.
    Matrix matrix_;                                                      ///< Frozen low-order system for the current solve.
    linalg::Vector<SolverReal, Exec> rhs_;                               ///< RHS of the current outer update.
    linalg::Vector<SolverReal, Exec> solution_;                          ///< Linear solution in owned-cell order.
    linalg::Solver<Matrix> linear_;                                      ///< Solves the frozen system and borrows the matrix.
    diagnostics::Status<Exec, bc::DiagnosticGroup, 
                              ts::DiagnosticGroup, 
                              transport::balance::DiagnosticGroup, 
                              tt::DiagnosticGroup> status_;              ///< Checks boundary, transport and time assembly.
    halo::Exchange<Storage, Exec> field_halo_;                           ///< Exchanges the current cell scalar.

    std::variant<std::monostate, 
                 CentroidConvection, 
                 GaussConvection> convection_;                           ///< Selected convection rule, or empty when convection is disabled.
    std::optional<df::DiffusionOperator<Exec, Real>> diffusion_;         ///< Present when diffusion is enabled.

    gr::GradientOperator<Exec> gradient_;                                ///< Cell gradient operator.
    std::optional<rec::StencilData<Space, Real>> stencil_;               ///< Cell and face data for high-order traces.
    std::optional<rec::MeshCellStencil<Space>> cell_stencil_;            ///< Bounds stencil used when limiting is active.
    Gradient gradients_;                                                 ///< Caller-owned extended scalar gradient.
    std::optional<fields::FieldStorage<Storage, 1, Exec>> factors_;      ///< Cell factors, initially one for an unlimited trace.
    std::optional<detail::QuadraticWorkspace<Exec, Storage>> quadratic_; ///< Fits cell polynomials and stores their derivatives.
    halo::Exchange<Storage, Exec> derivative_halo_;                      ///< Exchanges gradients and any reconstruction data.
    Kokkos::View<SolverReal*, Space> base_rhs_;                          ///< Low-order RHS saved when explicit corrections are active.

    std::optional<tt::AcceptedHistory<Storage, Exec, Real>> history_;    ///< Saved scalar and mass for the time derivative.
    Kokkos::View<Real*, Space> mass_values_;                             ///< Sampled masses of the current time layer.
    bool pending_step_ = false;                                          ///< True after a trial update and before acceptance.
    std::size_t accepted_steps_ = 0;                                     ///< Number of accepted steps since initialization.
    Real initial_time_ = 0;                                              ///< Physical time of the initial or restarted field.
    Real time_ = 0;                                                      ///< Time of the latest accepted field.

    /// @brief Checks the options before allocating the system.
    /// @param options Controls supplied by the caller.
    /// @return The validated options.
    static Options checked(Options options);

    /// @brief Visits the active convection operator when convection is enabled.
    /// @tparam Visit Host callable accepting the active operator by const reference.
    /// @param visit Called with the centroid or Gauss operator.
    template<class Visit>
    void with_convection(const Visit& visit) const {
        std::visit([&](const auto& convection) {
            if constexpr (!std::is_same_v<std::remove_cvref_t<decltype(convection)>, std::monostate>)
                visit(convection);
        }, convection_);
    }

    /// @brief Samples and validates the cell masses for the current time layer.
    /// @tparam Mass Device callable returning integrated mass for an owned cell.
    /// @param mass Mass provider at the time of the field being sampled.
    template<class Mass>
    void sample_mass(Mass mass) {
        tt::detail::validate_mass<Exec>(mass, owned_);
        mpi::guarded([&] {
            Kokkos::parallel_for("scalar_solver/sample_mass", Policy(exec_, 0, owned_),
                detail::SampleMass<Real, Mass, decltype(mass_values_)>{mass, mass_values_});
        });
    }

    /// @brief Uses the same accepted layers for full-field and increment solves.
    /// @tparam Increment True when the unknown is a correction to the current field.
    /// @tparam Target Scalar matrix and right-hand side.
    /// @param target Open system to update.
    template<bool Increment, class Target>
    void add_time_term(const Target& target) {
        const Real dt = static_cast<Real>(options_.time_step);
        const tt::CellMass current_mass{mass_values_};
        const auto add = [&](const auto& derivative, const auto& layers) {
            if constexpr (Increment) {
                temporal_.add_residual_async(field_.component(0), target.rhs, status_, derivative, current_mass, layers);
                temporal_.add_jacobian_async(target, status_, derivative, current_mass);
            } else {
                temporal_.add_system_async(target, status_, derivative, current_mass, layers);
            }
        };
        if (options_.time_scheme == nt::Scheme::Bdf2 && history_->size() == 2)
            add(nt::Bdf2{}.coefficients(dt), history_->template history<2>());
        else
            add(nt::BackwardEuler{}.coefficients(dt), history_->template history<1>());
    }

    /// @brief Updates ghost values, boundary values and gradients after a solve.
    /// @tparam Boundary,Law Scalar boundary view and flux law.
    /// @param boundary,law Data used for the boundary traces.
    /// @param time Time at which to evaluate profiles.
    template<class Boundary, class Law>
    void refresh_fields(const Boundary& boundary, const Law& law, Real time);

    /// @brief Prepares the current field for sources and high-order fluxes.
    /// @tparam Boundary,Law Scalar boundary view and flux law.
    /// @tparam Prepare Callable computing the selected limiter.
    /// @param boundary,law Boundary data and diffusion law.
    /// @param time Time at which to evaluate profiles.
    /// @param prepare Computes any limiter factors before exchanging derivatives.
    template<class Boundary, class Law, class Prepare>
    void prepare_iteration(const Boundary& boundary, const Law& law, Real time, const Prepare& prepare);

    /// @brief Prepares the field and adds time and face terms for the current trial.
    /// @tparam Target Writable scalar system for the increment.
    /// @tparam Boundary,Flux,Law,Inflow Policies for the face operators.
    /// @param target Matrix and residual to update.
    /// @param boundary,flux,law,inflow Inputs for the current face fluxes.
    /// @param time Physical time shared by all operators.
    template<class Target, class Boundary, class Flux, class Law, class Inflow>
    void assemble_transport(const Target& target, const Boundary& boundary, const Flux& flux,
                            const Law& law, const Inflow& inflow, Real time);

    /// @brief Assembles and solves the current equation for an increment.
    /// @tparam Boundary,Flux,Law,Source,Constraint,Inflow Policies passed to the public iteration methods.
    /// @param boundary,flux,law,source,constrain,inflow Data for one nonlinear iteration.
    /// @param time Physical time shared by all operators.
    /// @return Pre-update residual and linear solve statistics.
    template<class Boundary, class Flux, class Law, class Source, class Constraint, class Inflow>
    IterationResult<Real> iterate(const Boundary& boundary, const Flux& flux, const Law& law,
                                  const Source& source, const Constraint& constrain, const Inflow& inflow, Real time);

    /// @brief Builds the frozen low-order system and saves its RHS when corrections are active.
    /// @tparam Boundary Finalized scalar boundary manager or projected view for the solver mesh.
    /// @tparam Flux Provider of the integrated face mass flow rate.
    /// @tparam Law Diffusion coefficient law.
    /// @tparam Inflow Device policy supplying incoming scalar values from the boundary condition.
    /// @tparam Source Provider of source density per owned cell.
    /// @tparam TimeTerm Host callable adding the time term to the system, or a no-op for steady solves.
    /// @param boundary Boundary conditions used in the low-order system.
    /// @param flux Supplies the convective face mass flow rate.
    /// @param law Supplies the diffusion coefficient.
    /// @param inflow Policy evaluated only on incoming convective fluxes.
    /// @param source Supplies the source density.
    /// @param time Physical time used when evaluating face inputs.
    /// @param add_time Adds the time derivative before spatial assembly.
    template<class Boundary, class Flux, class Law, class Source, class Inflow, class TimeTerm>
    void assemble_base_system(const Boundary& boundary, const Flux& flux, const Law& law, const Source& source,
                              const Inflow& inflow, Real time, const TimeTerm& add_time);

    /// @brief Solves the assembled system and updates the scalar.
    /// @details Takes one full update for the base system. When corrections are active,
    /// runs the configured number of relaxed outer updates.
    /// @tparam Boundary Finalized scalar boundary manager or projected view for the solver mesh.
    /// @tparam Flux Provider of the integrated face mass flow rate.
    /// @tparam Law Diffusion coefficient law.
    /// @param boundary Boundary conditions used by the explicit corrections.
    /// @param flux Supplies the convective face mass flow rate.
    /// @param law Supplies the diffusion coefficient.
    /// @param time Physical time shared by all passes.
    /// @return Evaluation time and linear iteration count for each update.
    template<class Boundary, class Flux, class Law>
    StepResult<Real> solve_updates(const Boundary& boundary, const Flux& flux, const Law& law, Real time);

    /// @brief Fills provisional physical samples and differentiates all owned cells.
    /// @tparam Boundary Scalar conditions or projected physical conditions.
    /// @tparam Law Boundary flux conversion for the active physics.
    /// @param boundary Finalized conditions for this mesh.
    /// @param law Supplies the coefficient for prescribed fluxes.
    /// @param time Physical time used by boundary profiles.
    template<class Boundary, class Law>
    void compute_gradient(const Boundary& boundary, const Law& law, Real time);

    /// @brief Restores the base RHS and adds corrections using the prepared fields.
    /// @tparam Boundary Finalized scalar boundary manager or projected view for the solver mesh.
    /// @tparam Law Diffusion coefficient law.
    /// @tparam Correction Reader for the prepared cell gradients.
    /// @tparam AddConvection Host callable that adds the high-order convection correction to the RHS.
    /// @param boundary Boundary conditions used by the diffusion correction.
    /// @param law Supplies the diffusion coefficient.
    /// @param correction Supplies gradients for the nonorthogonal correction.
    /// @param time Physical time of the correction.
    /// @param add_convection Adds the selected convection correction, or does nothing when it is disabled.
    template<class Boundary, class Law, class Correction, class AddConvection>
    void assemble_corrected_rhs(const Boundary& boundary, const Law& law, const Correction& correction, Real time,
                                const AddConvection& add_convection);

    /// @brief Selects the convection reconstruction and runs the outer updates with it.
    /// @details Passes two callbacks to the outer loop. One computes limiter factors
    /// for the current scalar field when limiting is enabled. The other adds the
    /// difference between the high-order and upwind convection terms to the RHS.
    /// @tparam Boundary Finalized scalar boundary manager or projected view for the solver mesh.
    /// @tparam Flux Provider of the integrated face mass flow rate.
    /// @tparam Visit Host callable that runs the outer loop with the correction and limiter callbacks.
    /// @param boundary Boundary conditions used by the convection correction.
    /// @param flux Supplies the convective face mass flow rate.
    /// @param time Physical time used when evaluating the flux and boundary data.
    /// @param visit Receives the callbacks while their reconstruction views are available.
    template<class Boundary, class Flux, class Visit>
    void with_convection_correction(const Boundary& boundary, const Flux& flux, Real time, const Visit& visit);

    /// @brief Solves the frozen system and applies the relaxed update to the owned scalar.
    /// @param relaxation Fraction of the change from the current scalar to the linear solution.
    /// @return Number of linear iterations for this update.
    [[nodiscard]] int solve_linear_update(Real relaxation);
};

} // namespace krona::solvers::scalar
