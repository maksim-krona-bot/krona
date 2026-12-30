#pragma once

#include <krona/boundary/physical/diagnostic_group.hpp>
#include <krona/diagnostics/iteration_timer.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/linalg/bsr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/numerics/face_quadrature.hpp>
#include <krona/numerics/gradient/gradient_operator.hpp>
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/solvers/detail/quadratic.hpp>
#include <krona/solvers/compressible/detail/flux.hpp>
#include <krona/solvers/compressible/options.hpp>
#include <krona/solvers/compressible/result.hpp>
#include <krona/transport/euler/operator.hpp>
#include <krona/transport/viscous/operator.hpp>
#include <krona/transport/transient/accepted_history.hpp>
#include <krona/transport/transient/operator.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace krona::solvers::compressible {

namespace eu = transport::euler;
namespace fq = numerics::face_quadrature;
namespace vi = transport::viscous;
namespace gr = numerics::gradient;
namespace rec = numerics::reconstruction;
namespace ph = boundary::physical;
namespace tt = transport::transient;
namespace nt = numerics::time;

/// @brief Solves the five compressible equations on a partitioned static mesh.
/// @tparam Exec Execution space shared with the boundary manager.
/// @tparam Real Arithmetic type for the state, face physics and local pseudo-time step.
/// @tparam Properties Device-copyable model of shear viscosity and thermal conductivity.
/// @tparam EOS Device-copyable calorically perfect equation of state. Supplies checked
/// acoustic conversions in (p,T) and (rho,e), rho-e derivatives and constant cv().
/// @tparam Storage Value type of the primitive and reconstruction fields.
/// @details Owns the compact block system, linear solver and reconstruction workspace.
/// Borrows the writable conservative fields, primitives and primitive gradients.
/// Keep the communicator, mesh and fields alive. Call collective methods in the same order
/// on every rank. Steady boundary profiles use time zero; transient profiles use the new time level.
template<class Exec, class Real, class Properties, class EOS = thermodynamics::IdealGas<Real>,
         class Storage = StorageReal>
class Solver {
    using Space = typename Exec::memory_space;
    using Mesh = mesh::device::MeshView<Space>;
    using Connectivity = mesh::device::AuxConnectivityView<Space>;
    using Geometry = mesh::device::AuxGeometryView<Space>;
    using Matrix = linalg::BsrMatrix<SolverReal, Exec>;
    using Euler = eu::EulerOperator<eu::Thermodynamics<EOS>, detail::NumericalFlux<Real>, Exec, Real>;
    using Viscous = vi::ViscousOperator<Exec, Real, Properties, EOS>;

    // A pack's type depends on the component descriptors, regardless of the input field layout.
    template<class T, int N>
    using Pack = decltype(fields::pack(std::declval<fields::FieldView<T, N, Space>>()));
    using FactorStorage = fields::FieldStorage<Storage, 5, Exec>;
    using TemporalReal = std::common_type_t<Real, SolverReal>;      ///< Precision of the integrated time coefficients.
    using History = tt::AcceptedHistory<Real, Exec, void, 5>;       ///< Owned conservative snapshots on the fixed mesh.

    /// @brief Context fixed across all pseudo-time iterations of one solve.
    struct StepContext {
        Real time = 0;                                              ///< Physical time used for boundary evaluations.
        std::variant<std::monostate, 
                     nt::Derivative<TemporalReal, 1>, 
                     nt::Derivative<TemporalReal, 2>> derivative;   ///< Accepted-step derivative weights, absent for a steady solve.
    };

public:
    /// @brief Writable p, u, v, w and T in owned, ghost and boundary order.
    using PrimitivePack = Pack<Storage, 5>;
    /// @brief Writable Cartesian triples in primitive order on the same extended rows.
    using GradientPack = Pack<Storage, 15>;
    /// @brief Writable density, momentum and total energy density for owned cells.
    using ConservativePack = Pack<Real, 5>;

    /// @brief Binds the state fields and builds the reusable block system and halo exchanges.
    /// @param host Host partition used to build the sparsity pattern and patch catalog.
    /// @param mesh Device view of the same partition.
    /// @param connectivity Cell-to-face incidence in device memory.
    /// @param geometry Auxiliary metrics required by the chosen gradient scheme.
    /// @param halo_plan Peer ranges of the mesh's cell halo.
    /// @param conserved Writable owned-cell components rho,rho*u,rho*v,rho*w,rho*E.
    /// @param primitives Extended p,u,v,w,T fields initialized consistently with the conservative state.
    /// @param gradients Independent extended xyz triples in primitive component order.
    /// @param eos Equation of state consistent with the physical boundary model.
    /// @param properties Molecular transport model. Evaluated when viscous transport is enabled.
    /// @param options Numerical settings shared by all ranks.
    /// @param comm Communicator of the partition.
    /// @param exec Execution instance also used by the boundary manager.
    Solver(const mesh::host::MeshPart& host, Mesh mesh, Connectivity connectivity, Geometry geometry,
           mesh::host::HaloPlanView halo_plan, ConservativePack conserved, PrimitivePack primitives, GradientPack gradients,
           EOS eos, Properties properties, Options options,
           mpi::CommView comm, Exec exec = {});

    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;
    Solver(Solver&&) = delete;
    Solver& operator=(Solver&&) = delete;

    /// @brief Reports the polynomial degrees used by the owned quadratic stencils.
    /// @return Local counts of constant, linear and quadratic fits, in that order.
    [[nodiscard]] std::array<std::size_t, 3> quadratic_degree_counts() const noexcept {
        return quadratic_ ? quadratic_->degree_counts() : std::array<std::size_t, 3>{};
    }

    /// @brief Performs one pseudo-time update, including one linear solve.
    /// @tparam Boundary Finalized physical boundary manager for the solver mesh.
    /// @param boundary Finalized physical boundary manager using the same mesh, EOS and execution instance.
    /// @return Residual norms and diagnostics of the input iterate, linear iteration count and timings.
    /// On return, owned conservative fields, extended primitives and gradients contain the updated state.
    /// Primitive ghosts and boundary samples may still contain values from the input iterate.
    template<class Boundary>
    [[nodiscard]] IterationResult iterate(const Boundary& boundary);

    /// @brief Iterates until the spatial residual meets tolerance or the update limit is reached.
    /// @tparam Boundary Finalized physical boundary manager for the solver mesh.
    /// @tparam Observe Host callback accepting the evaluation index and its diagnostics.
    /// @param boundary Finalized physical boundary manager as in iterate().
    /// @param observe Host callback invoked on every rank after evaluating an iterate, with its
    /// zero-based index and report. The callback runs after any owned-state update.
    /// The reported residual always belongs to the evaluated input state. The final report has no linear solve.
    /// @return The convergence status, update count and initial and final residual norms.
    template<class Boundary, class Observe>
    [[nodiscard]] SolveResult solve_steady(const Boundary& boundary, const Observe& observe);

    /// @brief Solves to the configured stopping criterion without an iteration callback.
    /// @tparam Boundary Finalized physical boundary manager for the solver mesh.
    /// @param boundary Boundary conditions evaluated at time zero.
    /// @return Convergence status, update count and initial and final norms.
    template<class Boundary>
    [[nodiscard]] SolveResult solve_steady(const Boundary& boundary) {
        return solve_steady(boundary, [](int, const IterationResult&) {});
    }

    /// @brief Saves the initialized owned conservative state as the first accepted layer.
    /// @param initial_time Absolute physical time of the supplied state, including a snapshot time.
    void initialize_history(double initial_time = 0);

    /// @brief Reports the time of the latest accepted state.
    /// @return Absolute physical time, including the initial restart offset.
    [[nodiscard]] double time() const noexcept { return time_; }

    /// @brief Advances one fixed physical step and accepts the final state, including at the update limit.
    /// @tparam Boundary Finalized physical boundary manager for this solver's mesh and execution instance.
    /// @tparam Observe Host callback receiving the inner iteration index and its report on each rank.
    /// @param boundary Boundary conditions evaluated at the new physical time.
    /// @param observe Called after each residual evaluation and any update that follows it.
    /// The final callback reports the state about to be accepted.
    /// @return Accepted time, applied physical scheme and pseudo-time convergence information.
    template<class Boundary, class Observe>
    [[nodiscard]] StepResult advance(const Boundary& boundary, const Observe& observe);

    /// @brief Advances one physical step without an iteration callback.
    /// @tparam Boundary Finalized physical boundary manager for this solver.
    /// @param boundary Boundary conditions evaluated at the new physical time.
    /// @return Accepted time, applied physical scheme and pseudo-time convergence information.
    template<class Boundary>
    [[nodiscard]] StepResult advance(const Boundary& boundary) {
        return advance(boundary, [](int, const IterationResult&) {});
    }

private:
    Exec exec_;                                                              ///< Execution instance shared by work submissions.
    Options options_;                                                        ///< Numerics and iteration controls for this solve.
    Mesh mesh_;                                                              ///< Borrowed mesh for the local partition.
    Connectivity connectivity_;                                              ///< Borrowed cell-to-face incidence for the pseudo-time scale.
    ConservativePack conserved_;                                             ///< Borrowed owned conservative state.
    PrimitivePack field_;                                                    ///< Borrowed primitive state, including ghost cells and boundary slots.
    EOS eos_;                                                                ///< Thermodynamic closure shared by the flow operators.
    Properties properties_;                                                  ///< Molecular transport properties used for viscosity and heat conduction.
    Euler euler_;                                                            ///< Assembles the inviscid residual and compact Jacobian.
    std::optional<fq::PreparedRule<Space>> quadrature_;                      ///< Prepared Gauss face rule, when selected.
    std::optional<Viscous> viscous_;                                         ///< Borrows the plan held by euler_.
    rec::StencilData<Space, Real> stencil_;                                  ///< Mesh descriptors for reconstructing the face traces.
    rec::MeshCellStencil<Space> cell_stencil_;                               ///< Neighbourhood used to compute limiter bounds.
    linalg::FaceAssemblyPlan<Exec> assembly_;                                ///< Maps face and cell contributions to matrix blocks.
    Matrix matrix_;                                                          ///< Compact block matrix for one pseudo-time correction.
    linalg::Vector<SolverReal, Exec> rhs_, increment_;                       ///< Linear residual and conservative correction in owned-cell order.
    linalg::Solver<Matrix> linear_;                                          ///< Borrows matrix_.
    fields::FieldStorage<AccumulationReal, 5, Exec> residual_;               ///< Owned residual before conversion to the linear algebra precision.
    diagnostics::Status<Exec, ph::DiagnosticGroup,
                              tt::DiagnosticGroup,
                              eu::DiagnosticGroup,
                              vi::DiagnosticGroup> status_;                  ///< Checks boundary preparation and transport assembly.
    tt::TransientOperator<Exec, TemporalReal, 5> temporal_;                  ///< Integrated time contributions on owned cells.
    std::optional<History> history_;                                         ///< Allocated only for transient runs.
    double initial_time_ = 0;                                                ///< Starting time of this run, including a restart offset.
    double time_ = 0;                                                        ///< Time at the last accepted layer.
    std::uint64_t steps_ = 0;                                                ///< Physical steps accepted in this run.
    gr::GradientOperator<Exec> gradient_;                                    ///< Cell gradient operator shared across primitives.
    GradientPack gradients_;                                                 ///< Caller-owned primitive gradients.
    std::optional<FactorStorage> factors_;                                   ///< Limiter factors shared by the residual and boundary Jacobian.
    std::optional<solvers::detail::QuadraticWorkspace<Exec, PrimitivePack::components, Storage>> quadratic_;///< Fitting weights and derivative workspace for quadratic convection.
    halo::Exchange<Storage, Exec> field_halo_;                               ///< Exchanges primitive ghost cells.
    halo::Exchange<Storage, Exec> derivative_halo_;                          ///< Exchanges the active derivatives and limiter factors.

    /// @brief Validates settings before allocating the solver workspace.
    /// @param options Settings supplied by the caller.
    /// @return Validated solver settings.
    static Options checked(Options options);

    /// @brief Executes the common pseudo-time loop at the supplied physical context.
    /// @tparam Boundary Finalized boundary manager.
    /// @tparam Observe Host iteration callback.
    /// @param boundary Boundary manager for this mesh.
    /// @param observe Called for each residual evaluation on each rank.
    /// @param step Time and fixed derivative coefficients for the solve.
    /// @return Stopping reason, update count and residual norms.
    template<class Boundary, class Observe>
    SolveResult solve_iterations(const Boundary& boundary, const Observe& observe, const StepContext& step);

    /// @brief Prepares the fields, evaluates the residual and applies an update if requested.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam DecideUpdate Host callable returning whether to update for the current residual norm.
    /// @param boundary Boundary conditions for the mesh.
    /// @param step Physical time and derivative coefficients used in this evaluation.
    /// @param decide_update Called with the global residual norm before the Jacobian is assembled.
    /// @return Diagnostics of the evaluated state and any update that followed it.
    template<class Boundary, class DecideUpdate>
    IterationResult evaluate_iteration(const Boundary& boundary, const StepContext& step,
                                       const DecideUpdate& decide_update);

    /// @brief Exchanges primitive ghosts and prepares boundary samples and owned derivatives.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @param boundary Supplies physical samples for gradients and limiter bounds.
    /// @param time Physical time used to evaluate boundary conditions.
    template<class Boundary>
    void prepare_cell_fields(const Boundary& boundary, Real time);

    /// @brief Completes the physical traces and face gradients of the accepted solution.
    /// @tparam Boundary Physical boundary manager.
    /// @param boundary Conditions attached to the mesh.
    /// @param time Physical time of the accepted state.
    template<class Boundary>
    void finish_boundary(const Boundary& boundary, Real time);

    /// @brief Passes the inner and boundary traces selected by the reconstruction settings.
    /// @tparam Visit Host callable receiving the two trace bindings.
    /// @param visit Called with the configured inner and boundary traces.
    template<class Visit>
    void with_face_traces(const Visit& visit) const;

    /// @brief Prepares limiter factors and exchanges derivative fields before binding the Euler reconstruction.
    /// @tparam Rule Centroid or Gauss quadrature used by the Euler residual and limiter checks.
    /// @tparam Visit Host callable receiving the Euler reconstruction for both face sets.
    /// @param rule Selects the points at which the limiter checks the traces.
    /// @param visit Called with the bound primitive field and active trace formulas.
    template<class Rule, class Visit>
    void with_face_reconstruction(const Rule& rule, const Visit& visit);

    /// @brief Builds the RHS and measures the residual of the prepared state.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam Reconstruction Euler reconstruction supplying the states on both face sets.
    /// @tparam Rule Centroid or Gauss quadrature used by the Euler residual.
    /// @param boundary Supplies the exterior states and viscous boundary data.
    /// @param reconstruction Supplies the reconstructed primitive states.
    /// @param rule Quadrature used to integrate the Euler flux.
    /// @param step Physical time and derivative coefficients.
    /// @param result Receives the combined and per-equation norms.
    template<class Boundary, class Reconstruction, class Rule>
    void assemble_residual(const Boundary& boundary, const Reconstruction& reconstruction,
                           const Rule& rule, const StepContext& step, IterationResult& result);

    /// @brief Builds the compact Jacobian and adds the physical and pseudo-time diagonals.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam BoundaryReconstruction Euler reconstruction used for the boundary residual.
    /// @param boundary Supplies the boundary data used in the linearization.
    /// @param reconstruction Supplies the interior trace at boundary face centres.
    /// @param step Physical time and derivative coefficients.
    template<class Boundary, class BoundaryReconstruction>
    void assemble_jacobian(const Boundary& boundary, const BoundaryReconstruction& reconstruction,
                           const StepContext& step);

    /// @brief Solves for the correction and updates both owned state packs.
    /// @param result Receives the Krylov count, optional verified residual and phase timings.
    /// @param timer Measures the linear solve and state update when enabled.
    void solve_linear_update(IterationResult& result, diagnostics::IterationTimer& timer);
};

} // namespace krona::solvers::compressible
