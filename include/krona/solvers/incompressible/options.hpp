#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/solvers/scalar/options.hpp>
#include <krona/transport/incompressible/config.hpp>
#include <krona/transport/scalar/config.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>

#include <array>
#include <vector>

namespace krona::solvers::incompressible {

/// @brief Numerical controls for the constant-density segregated SIMPLE solver.
/// @details Scoped to constant density (`d(rho)/dt = 0`) on a single connected mesh domain.
/// All MPI tags must be nonnegative and pairwise distinct across ranks. On nonorthogonal meshes,
/// set `nonorthogonal_correction = true` and `diffusion_geometry.require_orthogonal = false`.
struct Options {
    double density = 1.0;                                              ///< Constant positive fluid density `rho`.
    bool convection = true;                                            ///< Assemble the momentum convection operator.
    bool transpose_viscous = false;                                    ///< Add explicit `div(tau - mu * grad(u))` for variable viscosity.
    double bulk_viscosity = 0.0;                                       ///< Bulk viscosity `zeta >= 0` used only when `transpose_viscous` is enabled.
    bool nonorthogonal_correction = false;                             ///< Apply explicit nonorthogonal diffusion corrections to momentum and `p'`.
    int nonorthogonal_correctors = 0;                                  ///< Extra Poisson RHS corrector passes when `nonorthogonal_correction` is enabled.
    transport::scalar::diffusion::DiffusionOptions diffusion_geometry; ///< Distance and orthogonality checks for diffusion stencils.
    numerics::gradient::Options gradient;                              ///< Cell gradient scheme shared by pressure and velocity derivatives.
    transport::scalar::ReconstructionOptions reconstruction;           ///< Face reconstruction and limiter settings for momentum convection.
    transport::scalar::FaceQuadrature convection_quadrature =
        transport::scalar::FaceQuadrature::Centroid;                   ///< Integration rule for momentum convection (`Centroid` only).
    transport::scalar::TimeScheme time_scheme =
        transport::scalar::TimeScheme::Steady;                         ///< `Steady`, `BackwardEuler`, or `Bdf2` time discretization.
    double time_step = 0.01;                                           ///< Fixed physical step size for transient runs.
    double velocity_relaxation = 0.7;                                  ///< Implicit Patankar under-relaxation factor `alpha_u` in `(0, 1]`.
    double pressure_relaxation = 0.3;                                  ///< Pressure update under-relaxation factor `alpha_p` in `(0, 1]`.
    int max_iterations = 200;                                          ///< Maximum SIMPLE outer iterations per steady solve or transient step.
    double momentum_tolerance = 1.0e-8;                                ///< Relative stopping target for the total momentum delta-form residual.
    double continuity_tolerance = 1.0e-8;                              ///< Relative stopping target for the pre-correction continuity residual.
    double absolute_tolerance = 0.0;                                   ///< Absolute residual floor combined via `max(abs_tol, rel_tol * ref)`.
    bool transient_rhie_chow_lag = true;                               ///< Include Choi/Majumdar transient history lag terms in Rhie-Chow fluxes.
    bool extrapolate_inlet_pressure = true;                            ///< Linearly extrapolate static `p` to `VelocityInlet` slots when using the default pressure BC projection.
    transport::incompressible::CompatibilityOptions compatibility;     ///< Pure-Neumann compatibility tolerances (outer-boundary check also allows `4 * max(eps<Real>, eps<Storage>)` boundary-flux rounding; RHS assembly roundoff is bounded in `SolverReal`/`AccumulationReal`).
    linalg::SolverOptions momentum_linear = make_default_momentum_linear(); ///< Krylov solver controls for the shared momentum matrix.
    linalg::SolverOptions pressure_linear = make_default_pressure_linear(); ///< Krylov solver controls for the SPD pressure-correction matrix.

    // Distinct caller-supplied MPI halo tags (all must be nonnegative and pairwise distinct).
    int velocity_tag = 91;                                             ///< MPI tag for exchanging `(u_x, u_y, u_z)`.
    int pressure_tag = 92;                                             ///< MPI tag for exchanging static pressure `p`.
    int pressure_correction_tag = 93;                                  ///< MPI tag for exchanging pressure correction `p'`.
    int diffusivity_tag = 94;                                          ///< MPI tag for exchanging momentum coefficient ratio `d_P`.
    int pressure_gradient_tag = 95;                                    ///< MPI tag for exchanging cell pressure gradient `grad(p)`.
    int pressure_correction_gradient_tag = 96;                         ///< MPI tag for exchanging `grad(p')` across nonorthogonal passes.
    int velocity_derivative_tag = 97;                                  ///< MPI tag for exchanging `grad(u)`, quadratic fits, and limiters.
    int pressure_pin_tag = 98;                                         ///< MPI tag for building the pure-Neumann pressure pin mask.

    /// @brief Reports whether momentum convection uses a high-order face reconstruction.
    /// @return True when convection is enabled and reconstruction is not `Upwind`.
    [[nodiscard]] bool reconstructs() const noexcept {
        return convection && reconstruction.method != transport::scalar::ReconstructionMethod::Upwind;
    }

    /// @brief Reports whether cell velocity gradients must be computed every SIMPLE iteration.
    /// @return True for transpose viscous terms, nonorthogonal correction, or gradient-based reconstruction.
    [[nodiscard]] bool needs_velocity_gradients() const noexcept {
        return transpose_viscous || nonorthogonal_correction ||
               (reconstructs() && reconstruction.method != transport::scalar::ReconstructionMethod::Quadratic);
    }

    /// @brief Reports whether the velocity field must carry extended boundary-face slots.
    /// @return True when velocity gradients or cell limiters read boundary values.
    [[nodiscard]] bool needs_velocity_boundary_samples() const noexcept {
        return needs_velocity_gradients() ||
               (reconstructs() && reconstruction.cell_limiter != transport::scalar::CellLimiter::None);
    }

    /// @brief Returns the number of Poisson solves performed per SIMPLE iteration.
    /// @return `1 + nonorthogonal_correctors` when `nonorthogonal_correction` is enabled, else `1`.
    [[nodiscard]] int poisson_passes() const noexcept {
        return nonorthogonal_correction ? 1 + nonorthogonal_correctors : 1;
    }

    /// @brief Returns all configured MPI tags in a fixed array for distinctness checks.
    /// @return Array of all 8 solver MPI tags.
    [[nodiscard]] std::array<int, 8> mpi_tags() const noexcept {
        return {velocity_tag, pressure_tag, pressure_correction_tag, diffusivity_tag,
                pressure_gradient_tag, pressure_correction_gradient_tag,
                velocity_derivative_tag, pressure_pin_tag};
    }

private:
    /// @brief Builds the default shared-momentum Krylov solver options.
    /// @return `FGMRES` with `RELAXATION` preconditioning (handles mixed-precision preconditioners).
    [[nodiscard]] static linalg::SolverOptions make_default_momentum_linear() {
        linalg::SolverOptions opt;
        opt.method = "FGMRES";
        opt.preconditioner = "RELAXATION";
        return opt;
    }

    /// @brief Builds the default pressure-correction Krylov solver options.
    /// @return `CG` with `AMG` preconditioning for the SPD Poisson matrix.
    [[nodiscard]] static linalg::SolverOptions make_default_pressure_linear() {
        linalg::SolverOptions opt;
        opt.method = "CG";
        opt.preconditioner = "AMG";
        return opt;
    }
};

namespace detail {

/// @brief Copies the controls for one Krylov solve into the linear algebra interface.
/// @param input Parsed controls for momentum or pressure correction.
/// @return Independent solver options with any unspecified backend overrides left unset.
[[nodiscard]] inline linalg::SolverOptions linear_options(const transport::incompressible::LinearOptions& input) {
    linalg::SolverOptions options;
    options.method = input.method;
    options.preconditioner = input.preconditioner;
    options.relative_tolerance = input.relative_tolerance;
    options.absolute_tolerance = input.absolute_tolerance;
    options.maximum_iterations = input.maximum_iterations;
    options.restart_length = input.restart_length;
    options.verify_residual = input.verify_residual;
    using Side = transport::incompressible::PreconditioningSide;
    switch (input.side) {
        case Side::Automatic: options.side = linalg::PreconditioningSide::Automatic; break;
        case Side::Left: options.side = linalg::PreconditioningSide::Left; break;
        case Side::Right: options.side = linalg::PreconditioningSide::Right; break;
    }
    options.trilinos.orthogonalization = input.trilinos.orthogonalization;
    options.trilinos.relaxation_type = input.trilinos.relaxation_type;
    options.trilinos.relaxation_sweeps = input.trilinos.relaxation_sweeps;
    options.trilinos.relaxation_damping = input.trilinos.relaxation_damping;
    options.trilinos.rbiluk_level_of_fill = input.trilinos.rbiluk_level_of_fill;
    options.trilinos.preconditioner_update_every = input.trilinos.preconditioner_update_every;
    return options;
}

} // namespace detail

/// @brief Copies the numerical controls for a SIMPLE solve.
/// @param config Parsed `[flow]` settings.
/// @return Solver options independent of the configuration lifetime.
/// @details The caller supplies viscosity and body force providers at solve time and
/// handles initialization, the number of physical steps and snapshot output.
[[nodiscard]] inline Options make_options(const transport::incompressible::Configuration& config) {
    Options options;
    options.density = config.density;
    options.convection = config.convection;
    options.transpose_viscous = config.transpose_viscous;
    options.bulk_viscosity = config.bulk_viscosity;
    options.nonorthogonal_correction = config.nonorthogonal_correction;
    options.nonorthogonal_correctors = config.nonorthogonal_correctors;
    options.diffusion_geometry = config.diffusion_geometry;
    options.gradient = config.gradient;
    options.reconstruction = config.reconstruction;
    options.convection_quadrature = config.convection_quadrature;
    options.time_scheme = config.time_scheme;
    options.time_step = config.time_step;
    options.velocity_relaxation = config.velocity_relaxation;
    options.pressure_relaxation = config.pressure_relaxation;
    options.max_iterations = config.max_iterations;
    options.momentum_tolerance = config.momentum_tolerance;
    options.continuity_tolerance = config.continuity_tolerance;
    options.absolute_tolerance = config.absolute_tolerance;
    options.transient_rhie_chow_lag = config.transient_rhie_chow_lag;
    options.extrapolate_inlet_pressure = config.extrapolate_inlet_pressure;
    options.compatibility = config.compatibility;
    options.momentum_linear = detail::linear_options(config.momentum_linear);
    options.pressure_linear = detail::linear_options(config.pressure_linear);
    options.velocity_tag = config.velocity_tag;
    options.pressure_tag = config.pressure_tag;
    options.pressure_correction_tag = config.pressure_correction_tag;
    options.diffusivity_tag = config.diffusivity_tag;
    options.pressure_gradient_tag = config.pressure_gradient_tag;
    options.pressure_correction_gradient_tag = config.pressure_correction_gradient_tag;
    options.velocity_derivative_tag = config.velocity_derivative_tag;
    options.pressure_pin_tag = config.pressure_pin_tag;
    return options;
}

/// @brief Options for coupling an optional constant-`cp` energy equation (`T`) via `solvers::scalar`.
struct ThermalOptions {
    double heat_capacity = 1.0;        ///< Constant positive specific heat capacity `c_p`.
    solvers::scalar::Options scalar{}; ///< Underlying scalar solver controls (uses tags 101 and 102 by default).

    /// @brief Constructs defaults with MPI tags distinct from `Options`.
    ThermalOptions() {
        scalar.time_scheme = transport::scalar::TimeScheme::Steady;
        scalar.field_tag = 101;
        scalar.gradient_tag = 102;
    }
};

/// @brief Builds temperature controls with the same time integration and mesh numerics as SIMPLE.
/// @param config Flow configuration with a thermal equation.
/// @return Independent thermal solver settings.
[[nodiscard]] inline ThermalOptions make_thermal_options(const transport::incompressible::Configuration& config) {
    const auto& thermal = config.thermal.value();
    ThermalOptions options;
    options.heat_capacity = thermal.heat_capacity;
    auto& scalar = options.scalar;
    scalar.time_scheme = config.time_scheme;
    scalar.time_step = config.time_step;
    scalar.gradient = config.gradient;
    scalar.diffusion_geometry = config.diffusion_geometry;
    scalar.nonorthogonal_correction = config.nonorthogonal_correction;
    scalar.reconstruction = thermal.reconstruction;
    scalar.outer = thermal.outer;
    scalar.linear = detail::linear_options(thermal.linear);
    scalar.field_tag = thermal.field_tag;
    scalar.gradient_tag = thermal.gradient_tag;
    return options;
}

/// @brief Convergence and conservation diagnostics recorded for one SIMPLE outer iteration.
struct IterationRecord {
    int iteration = 0;                                   ///< Zero-based SIMPLE iteration index within the solve or step.
    std::array<double, 3> momentum_residual{};           ///< Global L2 norms of delta-form momentum residuals `(r_x, r_y, r_z)`.
    double total_momentum_residual = 0.0;                ///< Euclidean norm combining all three momentum component residuals.
    double momentum_relative_residual = 0.0;             ///< `total_momentum_residual` normalized by the solve's reference norm.
    double continuity_residual = 0.0;                    ///< Global L2 norm of pre-correction `-\sum_f m_f^*`.
    double continuity_relative_residual = 0.0;           ///< `continuity_residual` normalized by the solve's reference norm.
    double post_correction_continuity_residual = 0.0;    ///< Global L2 norm of post-correction `-\sum_f m_f`.
    double boundary_mass_imbalance = 0.0;                ///< Global net outward boundary mass flux `\sum_{f\in\partial\Omega} m_f`.
    std::array<int, 3> momentum_linear_iterations{};     ///< Krylov iterations for each velocity component solve.
    int pressure_linear_iterations = 0;                  ///< Sum of Krylov iterations across all Poisson passes in this iteration.
    bool pressure_anchored = false;                      ///< True when at least one rank had a Dirichlet `PressureOutlet` anchor.
    double pressure_compatibility_imbalance = 0.0;       ///< Pre-pinning global RHS sum when unanchored (`0` when anchored).
};

/// @brief Summary returned by one steady SIMPLE solve (or the outer loop of one transient step).
struct SolveResult {
    bool converged = false;                ///< True when both momentum and continuity met the stopping tolerances.
    int iterations = 0;                    ///< Number of SIMPLE iterations performed.
    bool pressure_anchored = false;        ///< Anchor status observed in the last SIMPLE iteration.
    std::vector<IterationRecord> history;  ///< Per-iteration convergence and mass-balance records.
};

/// @brief Result of one accepted transient incompressible step.
/// @tparam Real Floating-point type used for physical time.
template<class Real>
struct StepResult {
    Real time = Real{0};                                                  ///< Accepted physical time of the updated fields.
    transport::scalar::TimeScheme scheme =
        transport::scalar::TimeScheme::BackwardEuler;                     ///< Scheme actually used (startup uses `BackwardEuler`).
    SolveResult solve;                                                    ///< SIMPLE outer-iteration summary for this step.
};

} // namespace krona::solvers::incompressible
