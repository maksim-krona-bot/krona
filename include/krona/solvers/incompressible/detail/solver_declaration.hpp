#pragma once

#include <krona/boundary/physical/manager.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/host/halo_plan.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/numerics/gradient/gradient_operator.hpp>
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/time/derivative.hpp>
#include <krona/solvers/incompressible/detail/kernels.hpp>
#include <krona/solvers/incompressible/detail/quadratic.hpp>
#include <krona/solvers/incompressible/options.hpp>
#include <krona/solvers/incompressible/result.hpp>
#include <krona/solvers/incompressible/coupling.hpp>
#include <krona/transport/incompressible/boundary_adapters.hpp>
#include <krona/transport/incompressible/continuity.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/incompressible/pressure_pin.hpp>
#include <krona/transport/incompressible/pressure_source.hpp>
#include <krona/transport/incompressible/relaxation.hpp>
#include <krona/transport/incompressible/rhie_chow.hpp>
#include <krona/transport/incompressible/transpose_viscous.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/scalar/convection/operator.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/transport/transient/mass.hpp>
#include <krona/transport/transient/operator.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace krona::solvers::incompressible {

namespace inc = transport::incompressible;
namespace ts = transport::scalar;
namespace cv = ts::convection;
namespace df = ts::diffusion;
namespace tt = transport::transient;
namespace gr = numerics::gradient;
namespace rec = numerics::reconstruction;
namespace nt = numerics::time;
namespace bp = boundary::physical;

/// @brief Segregated constant-density SIMPLE solver for incompressible finite-volume flows.
/// @tparam Exec Kokkos execution space shared by the mesh, boundary manager, and linear solves.
/// @tparam Real Arithmetic type used by transport, Rhie-Chow, and time operators (must match `boundary`).
/// @tparam Storage Value type stored in velocity, pressure, flux, diffusivity, and gradient fields.
/// @tparam Layout Kokkos layout of the borrowed velocity and pressure `FieldView` handles.
/// @details Assembles one shared momentum CSR matrix with three delta-form residuals
/// (`(A + D) * du = b - A * u^k`, `u^* = u^k + du`) and one SPD pressure-correction CSR matrix
/// compatible with CG + AMG. Handles constant or variable dynamic viscosity (with optional explicit
/// transpose viscous terms), steady / `BackwardEuler` / `BDF2` time stepping, nonorthogonal corrector
/// passes reusing frozen `grad(p')^{(k)}`, pure-Neumann compatibility checks and symmetric pinning
/// on a single connected mesh domain, and distinct caller-supplied MPI halo tags.
/// Keep mesh storage, communicator, and borrowed field and gradient allocations alive for this object's
/// lifetime. Call setup and solve methods in the same order on every rank.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal,
         class Storage = StorageReal, class Layout = Kokkos::LayoutLeft>
class SimpleSolver {
    using Space = typename Exec::memory_space;
    using Mesh = mesh::device::MeshView<Space>;
    using OwnPolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using LocalPolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using Matrix = linalg::CsrMatrix<SolverReal, Exec>;
    using StorageView = Kokkos::View<Storage*, Space>;
    using ConstFluxView = typename fields::FieldView<const Storage, 1, Space, Layout>::view_type;
    using MaskView = Kokkos::View<std::int32_t*, Space>;
    using AllStatus = diagnostics::Status<Exec,
                                          ts::DiagnosticGroup, transport::balance::DiagnosticGroup,
                                          tt::DiagnosticGroup,
                                          inc::DiagnosticGroup>;

public:
    using VelocityField = fields::FieldView<Storage, 3, Space, Layout>;    ///< Writable 3-component velocity field in local mesh order.
    using PressureField = fields::FieldView<Storage, 1, Space, Layout>;    ///< Writable scalar pressure field in local mesh order.
    using VelocityGradient = fields::FieldView<Storage, 9, Space, Layout>; ///< Cartesian triples for u, v and w.
    using PressureGradient = fields::FieldView<Storage, 3, Space, Layout>; ///< Cartesian pressure gradient.
    using MassFlux = fields::FieldView<Storage, 1, Space, Layout>;         ///< One signed, integrated mass flow per local face.

    /// @brief Builds the reusable momentum/pressure systems and binds caller-owned velocity and pressure fields.
    /// @param host Host mesh partition used to build CSR graphs in local cell order.
    /// @param mesh Device mesh view for the same partition, with grouped faces, geometry, and halo maps.
    /// @param connectivity Device `CellFaces` auxiliary connectivity.
    /// @param geometry Device auxiliary geometry metrics required by gradient/diffusion settings.
    /// @param halo_plan Host halo peer plan matching `mesh`.
    /// @param velocity Extended Cartesian velocity.
    /// @param pressure Extended static pressure.
    /// @param grad_u Extended velocity derivatives initialized to zero on binding.
    /// @param grad_p Extended pressure derivatives initialized to zero on binding.
    /// @param mass_flux Writable storage for the corrected face flux, initialized on the first solve.
    /// @param options Numerical controls, relaxation factors, tolerances, and distinct MPI tags.
    /// @param comm Live MPI communicator spanning all mesh partitions.
    /// @param exec Execution space instance shared with the physical boundary manager.
    SimpleSolver(const mesh::host::MeshPart& host,
                 Mesh mesh,
                 mesh::device::AuxConnectivityView<Space> connectivity,
                 mesh::device::AuxGeometryView<Space> geometry,
                 mesh::host::HaloPlanView halo_plan,
                 VelocityField velocity,
                 PressureField pressure,
                 VelocityGradient grad_u, PressureGradient grad_p, MassFlux mass_flux,
                 Options options,
                 mpi::CommView comm,
                 Exec exec = {});

    SimpleSolver(const SimpleSolver&) = delete;
    SimpleSolver& operator=(const SimpleSolver&) = delete;
    SimpleSolver(SimpleSolver&&) = delete;
    SimpleSolver& operator=(SimpleSolver&&) = delete;

    /// @brief Returns the configured numerical options.
    /// @return Const reference to the validated solver options.
    [[nodiscard]] const Options& options() const noexcept { return options_; }

    /// @brief Sets a host callback for each completed SIMPLE iteration, including the last.
    /// @param observer Called synchronously on this rank. Pass an empty function to disable reporting.
    void set_iteration_observer(std::function<void(const IterationRecord&)> observer) {
        observer_ = std::move(observer);
    }

    /// @brief Returns the latest signed face-integrated mass flow rate view (`extent == n_faces`).
    /// @return Read-only component indexed by local face ID.
    [[nodiscard]] ConstFluxView mass_flux() const noexcept { return mass_flux_; }

    /// @brief Wraps the latest corrected face mass flow rate as a `ConvectionOperator` flux provider.
    /// @return `transport::scalar::convection::FaceMassFlux` reading `mass_flux()`.
    [[nodiscard]] cv::FaceMassFlux<ConstFluxView> mass_flux_provider() const noexcept {
        return {mass_flux_};
    }

    /// @brief Reports whether the most recent solve detected a global Dirichlet pressure anchor.
    /// @return Anchor flag once a solve has run, or `std::nullopt` before the first solve.
    [[nodiscard]] std::optional<bool> pressure_anchored() const noexcept { return last_anchored_; }

    /// @brief Returns the number of accepted transient steps since `initialize_history()`.
    /// @return Accepted physical step counter.
    [[nodiscard]] std::size_t accepted_steps() const noexcept { return accepted_steps_; }

    /// @brief Marks cached face mass fluxes stale so the next steady solve reinitializes them from `velocity`.
    void reset_mass_flux() noexcept { mass_flux_initialized_ = false; }

    /// @brief Returns the polynomial-degree counts when quadratic momentum reconstruction is active.
    /// @return Owned-cell counts of constant, linear, and quadratic fits (zeros when inactive).
    [[nodiscard]] std::array<std::size_t, 3> quadratic_degree_counts() const noexcept {
        return quadratic_ ? quadratic_->degree_counts() : std::array<std::size_t, 3>{};
    }

    /// @brief Returns the target physical time for the next transient step (or `0` in steady mode).
    /// @return Next physical evaluation time.
    [[nodiscard]] Real next_time() const;

    /// @brief Records the initial velocity and face mass flux for a transient simulation.
    /// @tparam Boundary Finalized `boundary::physical::Manager` with `boundary_real_t<Boundary> == Real`.
    /// @param boundary Physical boundary manager used to evaluate initial boundary mass fluxes.
    /// @param initial_time Physical time of the caller-initialized velocity and pressure fields.
    template<class Boundary>
    void initialize_history(const Boundary& boundary, Real initial_time = Real{0});

    /// @brief Initializes face mass fluxes directly from the current velocity field and `boundary`.
    /// @tparam Boundary Finalized `boundary::physical::Manager` with `boundary_real_t<Boundary> == Real`.
    /// @param boundary Physical boundary manager matching the solver mesh and execution instance.
    /// @param time Physical evaluation time passed to boundary providers.
    /// @details The caller must synchronize velocity ghosts before this call.
    template<class Boundary>
    void initialize_mass_flux(const Boundary& boundary, Real time = Real{0});

    /// @brief Collectively solves the steady incompressible equations via segregated SIMPLE.
    /// @tparam Boundary Finalized `boundary::physical::Manager` with `boundary_real_t<Boundary> == Real`.
    /// @tparam Viscosity Face dynamic viscosity provider or CoupledTransport.
    /// @tparam BodyForce `detail::NoMomentumSource` or device-callable returning `math::Vector3<...>` per owned cell.
    /// @tparam PressureBoundary `detail::DefaultPressureBoundary` or a finalized scalar pressure boundary view
    ///                          (`boundary::scalar::Manager` or `PressureProjectionView`) for physical `p`.
    /// @param boundary Finalized physical boundary manager for this mesh and execution instance.
    /// @param viscosity Face law or an equation that supplies it and joins the convergence check.
    /// @param body_force Optional volumetric momentum source `f_P` (defaults to zero).
    /// @param pressure_boundary Optional boundary view for filling physical `p` slots (for example,
    ///                          `NormalGradient{rho * dot(g, n)}` under body forces). Defaults to
    ///                          `pressure_boundary_view(boundary)` plus optional inlet extrapolation.
    ///                          The pressure-correction solve for `p'` always uses
    ///                          `pressure_correction_boundary_view(boundary)`.
    /// @return Convergence flag, iteration count, anchor status, and per-iteration residual/mass history.
    template<class Boundary, class Viscosity,
             class BodyForce = detail::NoMomentumSource,
             class PressureBoundary = detail::DefaultPressureBoundary>
    [[nodiscard]] SolveResult solve_steady(const Boundary& boundary,
                                           const Viscosity& viscosity,
                                           const BodyForce& body_force = {},
                                           const PressureBoundary& pressure_boundary = {});

    /// @brief Collectively advances one fixed transient step (`BackwardEuler` or `BDF2`) and accepts the state.
    /// @tparam Boundary Finalized `boundary::physical::Manager` with `boundary_real_t<Boundary> == Real`.
    /// @tparam Viscosity Face dynamic viscosity provider or CoupledTransport.
    /// @tparam BodyForce `detail::NoMomentumSource` or device-callable returning `math::Vector3<...>` per owned cell.
    /// @tparam PressureBoundary `detail::DefaultPressureBoundary` or a finalized scalar pressure boundary view
    ///                          (`boundary::scalar::Manager` or `PressureProjectionView`) for physical `p`.
    /// @param boundary Finalized physical boundary manager for this mesh and execution instance.
    /// @param viscosity Face law or an equation that advances with the flow.
    /// @param body_force Optional volumetric momentum source `f_P` evaluated at `next_time()`.
    /// @param pressure_boundary Optional boundary view for filling physical `p` slots at `next_time()`.
    ///                          When supplied, `extrapolate_inlet_pressure` is skipped so explicit patch
    ///                          conditions are preserved; `p'` always uses
    ///                          `pressure_correction_boundary_view(boundary)`.
    /// @return Accepted time, actual time scheme used (startup uses `BackwardEuler`), and SIMPLE summary.
    template<class Boundary, class Viscosity,
             class BodyForce = detail::NoMomentumSource,
             class PressureBoundary = detail::DefaultPressureBoundary>
    [[nodiscard]] StepResult<Real> advance(const Boundary& boundary,
                                           const Viscosity& viscosity,
                                           const BodyForce& body_force = {},
                                           const PressureBoundary& pressure_boundary = {});

private:
    using CentroidConvection = cv::ConvectionOperator<Exec, Real>;
    using MassProvider = tt::DensityVolumeMass<Kokkos::View<const GeometryReal*, Space>, Real>;

    Exec exec_;                                                         ///< Execution instance shared with operators, halos, and boundary manager.
    mpi::CommView comm_;                                                ///< Communicator spanning all mesh partitions.
    std::function<void(const IterationRecord&)> observer_;              ///< Optional host progress callback.
    Options options_;                                                   ///< Validated numerical controls and MPI tags.
    Real rho_;                                                          ///< Constant positive fluid density.
    Mesh mesh_;                                                         ///< Borrowed device mesh view.
    mesh::device::AuxConnectivityView<Space> connectivity_;             ///< Borrowed device `CellFaces` adjacency.
    mesh::device::AuxGeometryView<Space> geometry_;                     ///< Borrowed device auxiliary geometry cache.
    mesh::host::HaloPlanView halo_plan_;                                ///< Borrowed host halo peer plan (used for lazy pin-mask setup).
    VelocityField velocity_;                                            ///< Borrowed 3-component velocity field updated in place.
    PressureField pressure_;                                            ///< Borrowed scalar pressure field updated in place.
    VelocityGradient grad_u_;                                           ///< Borrowed extended velocity gradients.
    PressureGradient grad_p_;                                           ///< Borrowed extended pressure gradients.
    typename MassFlux::view_type mass_flux_;                            ///< Shared corrected flux in local face order.
    std::size_t owned_ = 0;                                             ///< Owned cell count (`n_own`).
    std::size_t cells_ = 0;                                             ///< Real cell count (`n_cells`, owned plus MPI ghosts).
    std::size_t faces_ = 0;                                             ///< Local face count (`n_faces`).

    transport::balance::SourceOperator<Exec, Real> sources_;            ///< Integrates `-V_P * grad(p)_P` over owned cells.
    tt::TransientOperator<Exec, Real, 1> temporal1_;                    ///< Adds the shared implicit time diagonal to `mom_matrix_`.
    tt::TransientOperator<Exec, Real, 3> temporal3_;                    ///< Adds the 3-component transient residual to `mom_r_`.
    linalg::FaceAssemblyPlan<Exec> assembly_;                           ///< Shared CSR graph and face/row entry maps.

    Matrix mom_matrix_;                                                 ///< Shared momentum CSR matrix `(A + D)`.
    linalg::Vector<SolverReal, Exec> mom_rhs_;                          ///< Active component RHS for momentum solves.
    linalg::Vector<SolverReal, Exec> mom_sol_;                          ///< Active component delta solution `du_c`.
    linalg::Solver<Matrix> mom_linear_;                                 ///< Linear solver borrowing `mom_matrix_`.

    Matrix p_matrix_;                                                   ///< SPD pressure-correction CSR matrix.
    linalg::Vector<SolverReal, Exec> p_rhs_;                            ///< Active pressure-correction RHS (after pinning if unanchored).
    linalg::Vector<SolverReal, Exec> p_sol_;                            ///< Solved pressure correction `p'`.
    linalg::Solver<Matrix> p_linear_;                                   ///< Linear solver borrowing `p_matrix_` (CG + AMG by default).

    AllStatus status_;                                                  ///< Reusable diagnostic batch status.
    std::optional<CentroidConvection> convection_;                      ///< Momentum convection operator (when enabled).
    df::DiffusionOperator<Exec, Real> mom_diffusion_;                   ///< Momentum viscous diffusion operator.
    df::DiffusionOperator<Exec, Real> p_diffusion_;                     ///< Pressure-correction Poisson diffusion operator.
    gr::GradientOperator<Exec> gradient_;                               ///< Shared by velocity, pressure and its correction.

    // Fields and workspace owned by the solver.
    fields::FieldStorage<Storage, 3, Exec> velocity_prev_;              ///< Previous-iteration velocity `u^k` (owned plus ghosts) for Rhie-Chow lag.
    fields::FieldStorage<Storage, 1, Exec> p_prime_;                    ///< Pressure correction `p'` with extended boundary slots.
    fields::FieldStorage<Storage, 1, Exec> d_p_;                        ///< Momentum coefficient ratio `d_P = V_P / a_P_eff` (owned plus ghosts).
    fields::FieldStorage<Storage, 3, Exec> grad_p_prime_;               ///< Cell gradient `grad(p')` (owned plus ghosts).
    fields::FieldStorage<SolverReal, 3, Exec> mom_r_;                   ///< Three delta-form momentum residuals assembled simultaneously.
    StorageView bc_diag_;                                               ///< Scratch `n_own` buffer for isotropic viscous boundary diagonals.
    StorageView mass_flux_star_;                                        ///< Predicted Rhie-Chow face mass flow rates `m_f^*`.
    StorageView mass_flux_prev_;                                        ///< Previous-iteration face mass flow rates `m_f^prev`.
    Kokkos::View<SolverReal*, Space> base_p_rhs_;                       ///< Pre-correction continuity RHS `-\sum_f m_f^*` (before pinning).
    Kokkos::View<SolverReal*, Space> cont_check_;                       ///< Scratch owned-cell view for post-correction continuity residual.

    // Distinct halo exchangers (one per field group, each with its own caller-supplied tag).
    halo::Exchange<Storage, Exec> velocity_halo_;                       ///< Exchanges `(u_x, u_y, u_z)`.
    halo::Exchange<Storage, Exec> pressure_halo_;                       ///< Exchanges `p`.
    halo::Exchange<Storage, Exec> p_prime_halo_;                        ///< Exchanges `p'`.
    halo::Exchange<Storage, Exec> d_p_halo_;                            ///< Exchanges `d_P`.
    halo::Exchange<Storage, Exec> grad_p_halo_;                         ///< Exchanges `grad(p)`.
    halo::Exchange<Storage, Exec> grad_p_prime_halo_;                   ///< Exchanges `grad(p')` across nonorthogonal passes.

    // Reconstruction and limiter workspace.
    std::optional<rec::StencilData<Space, Real>> stencil_;               ///< Face stencil data for high-order momentum traces.
    std::optional<rec::MeshCellStencil<Space>> cell_stencil_;            ///< Cell bounds stencil for momentum slope limiters.
    std::optional<fields::FieldStorage<Storage, 3, Exec>> factors_;      ///< Per-component momentum limiter factors.
    std::optional<detail::QuadraticWorkspace<Exec, Storage>> quadratic_; ///< Quadratic polynomial fits for all 3 velocity components.
    halo::Exchange<Storage, Exec> vel_deriv_halo_;                       ///< Exchanges `grad_u_`, quadratic fits, and limiter factors.

    // Lazy pure-Neumann pressure pin state (single connected domain).
    std::optional<inc::PressurePinSelection> pin_selection_;            ///< Deterministic global pin cell when unanchored.
    std::optional<MaskView> pin_mask_;                                  ///< Device mask marking the pinned owned or ghost cell.

    // Transient accepted history (stores ghost-filled velocity and face mass flux for Rhie-Chow lag).
    std::size_t hist_capacity_ = 0;                                     ///< `0` steady, `1` Backward Euler, `2` BDF2.
    std::size_t hist_size_ = 0;                                         ///< Number of accepted time levels stored.
    std::size_t hist_latest_ = 0;                                       ///< Slot holding the most recently accepted time level.
    std::array<std::optional<fields::FieldStorage<Storage, 3, Exec>>, 2> u_hist_; ///< Accepted velocity snapshots (owned plus ghosts).
    std::array<StorageView, 2> m_hist_;                                 ///< Accepted face mass flow rate snapshots.
    std::size_t accepted_steps_ = 0;                                    ///< Accepted transient steps since `initialize_history()`.
    Real initial_time_ = Real{0};                                       ///< Physical time of the initial field.
    Real time_ = Real{0};                                               ///< Physical time of the most recent accepted state.
    bool mass_flux_initialized_ = false;                                ///< True once `mass_flux_` holds valid fluxes.
    std::optional<bool> last_anchored_;                                 ///< Anchor status reported by the latest solve.

    /// @brief Validates solver options and MPI tag uniqueness before allocating storage.
    /// @param options Caller-supplied options.
    /// @return Validated copy of `options`.
    static Options checked(Options options);

    /// @brief Computes global Euclidean norm `||view||_2` over `[0, owned_)` in `AccumulationReal`.
    /// @tparam View Readable rank-one floating-point view.
    /// @param view Device view covering `[0, owned_)`.
    /// @param label Kokkos kernel label.
    /// @return Global L2 norm across `comm_`.
    template<class View>
    [[nodiscard]] double global_l2(View view, const char* label) const;

    /// @brief Computes global net outward boundary mass flux `\sum_{f \in \partial\Omega} m_f`.
    /// @param flux Face mass flow rate view covering `[n_inner_faces, n_faces)`.
    /// @return Global signed sum across `comm_`.
    [[nodiscard]] double global_boundary_sum(ConstFluxView flux) const;

    /// @brief Updates the physical pressure boundary samples, including optional inlet extrapolation.
    /// @tparam Boundary Physical boundary manager.
    /// @tparam PressureBoundary Scalar pressure view or default projection.
    /// @param boundary Physical conditions.
    /// @param pressure_boundary Pressure conditions for this step.
    /// @param time Evaluation time.
    /// @param corrected Apply the current tangential increments.
    template<class Boundary, class PressureBoundary>
    void fill_pressure_samples(const Boundary& boundary, const PressureBoundary& pressure_boundary,
                               Real time, bool corrected);

    /// @brief Updates the three components of the physical face velocity together.
    /// @tparam Boundary Physical boundary manager.
    /// @param boundary Conditions for this mesh.
    /// @param time Evaluation time.
    /// @param corrected Apply the current tangential increments.
    template<class Boundary>
    void fill_velocity_samples(const Boundary& boundary, Real time, bool corrected);

    /// @brief Refreshes `p` ghosts, boundary slots, and `grad(p)` (with ghosts).
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam PressureBoundary `detail::DefaultPressureBoundary` or a caller-supplied scalar pressure boundary view.
    /// @param boundary Physical boundary manager.
    /// @param pressure_boundary Explicit physical pressure boundary view, or `DefaultPressureBoundary{}` to project `boundary`.
    /// @param time Evaluation time.
    /// @param refresh_twice When true and nonorthogonal correction (or default inlet extrapolation) is active, refreshes boundary slots once more.
    template<class Boundary, class PressureBoundary>
    void prepare_pressure_field(const Boundary& boundary, const PressureBoundary& pressure_boundary,
                                Real time, bool refresh_twice);

    /// @brief Fits the velocity reconstruction and prepares the derivative exchange.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @param boundary Physical boundary manager.
    /// @param time Evaluation time.
    template<class Boundary>
    void prepare_velocity_derivatives(const Boundary& boundary, Real time);

    /// @brief Copies `velocity_` (with current ghosts) and `mass_flux_` into the previous-iteration lag buffers.
    void snapshot_previous_iterate();

    /// @brief Exchanges velocity and computes owned gradients without changing face fluxes.
    /// @tparam Boundary Physical boundary manager.
    /// @param boundary Flow patches for the corrected velocity.
    /// @param time Current physical time.
    template<class Boundary>
    void refresh_velocity(const Boundary& boundary, Real time);

    /// @brief Copies the current `velocity_` (owned + ghosts) and `mass_flux_` into the next transient slot.
    void accept_current_step();

    /// @brief Runs the segregated SIMPLE outer loop for steady or single-step transient solves.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam Viscosity Face dynamic viscosity provider or CoupledTransport.
    /// @tparam BodyForce `NoMomentumSource` or volumetric force functor.
    /// @tparam PressureBoundary `DefaultPressureBoundary` or explicit scalar pressure boundary view.
    /// @tparam TimeTerm Callable adding transient Jacobian and residual terms, or no-op in steady mode.
    /// @tparam RcTransient Callable invoking `compute_rhie_chow_mass_flux_async` with active transient lag.
    /// @param boundary Physical boundary manager.
    /// @param viscosity Dynamic viscosity provider.
    /// @param body_force Optional volumetric momentum source.
    /// @param pressure_boundary Explicit physical pressure boundary view, or `DefaultPressureBoundary{}`.
    /// @param time Evaluation time.
    /// @param add_time Adds implicit diagonal and 3-component residual time terms.
    /// @param run_rhie_chow Dispatches Rhie-Chow with steady or active transient history lag.
    /// @return Convergence summary and per-iteration diagnostics.
    template<class Boundary, class Viscosity, class BodyForce, class PressureBoundary,
             class TimeTerm, class RcTransient>
    [[nodiscard]] SolveResult run_simple_loop(const Boundary& boundary,
                                              const Viscosity& viscosity,
                                              const BodyForce& body_force,
                                              const PressureBoundary& pressure_boundary,
                                              Real time,
                                              const TimeTerm& add_time,
                                              const RcTransient& run_rhie_chow);

    /// @brief Builds momentum convection reconstruction policies and invokes `visit` with per-component adders.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam Visit Callable accepting `(add_component_residual, prepare_limiters)`.
    /// @param boundary Physical boundary manager.
    /// @param time Evaluation time.
    /// @param visit Callback executed while temporary reconstruction descriptors remain alive.
    template<class Boundary, class Visit>
    void with_momentum_convection_residual(const Boundary& boundary, Real time, const Visit& visit);

    /// @brief Solves the three delta-form momentum systems and updates `velocity_` to `u^* = u^k + du`.
    /// @param mom_res Global L2 norms of the three delta-form residuals.
    /// @return Linear iteration counts for `(x, y, z)`.
    [[nodiscard]] std::array<int, 3> solve_momentum_deltas(const std::array<double, 3>& mom_res);

    /// @brief Lazily builds the single-domain pure-Neumann pin mask using one collective halo exchange.
    /// @return Reference to the cached device pin mask view.
    const MaskView& ensure_pin_mask();

    /// @brief Assembles the SPD pressure-correction system, runs compatibility/pinning, solves passes, and corrects fluxes.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @param boundary Physical boundary manager.
    /// @param time Evaluation time.
    /// @param record Current `IterationRecord` populated with continuity, anchor, imbalance, and Krylov counts.
    template<class Boundary>
    void solve_pressure_correction(const Boundary& boundary, Real time, IterationRecord& record);

    /// @brief Applies `u <- u^* - d_P * grad(p')` and `p <- p + alpha_p * p'`, then checks post-correction continuity.
    /// @param record Current `IterationRecord` populated with post-correction continuity and boundary imbalance.
    void update_fields_and_check_continuity(IterationRecord& record);
};

} // namespace krona::solvers::incompressible
