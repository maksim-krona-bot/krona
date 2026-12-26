#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/transport/compressible/config.hpp>
#include <krona/transport/euler/status.hpp>

#include <array>
#include <optional>

namespace krona::solvers::compressible {

/// @brief Fixed-step physical-time controls for a transient flow solve.
struct TimeOptions {
    transport::compressible::TimeScheme scheme = 
                            transport::compressible::TimeScheme::BackwardEuler;   ///< Implicit derivative formula.
    double dt = 0.01;                                                             ///< Physical time increment used by advance().
};

/// @brief Numerical controls for the compressible equations.
struct Options {
    bool viscous_enabled = false;                                             ///< Adds viscous momentum and energy fluxes when enabled.
    double bulk_viscosity = 0;                                                ///< Bulk viscosity used by the viscous operator.
    transport::compressible::Flux flux = transport::compressible::Flux::Hllc; ///< Riemann flux for the Euler residual.
    transport::compressible::ReconstructionOptions reconstruction;            ///< Face reconstruction method and limiter settings.
    numerics::gradient::Options gradient;                                     ///< Standalone cell gradient scheme and its controls.
    transport::compressible::PseudoTimeOptions pseudo_time;                   ///< CFL, relaxation and stopping criteria for corrections.
    linalg::SolverOptions linear;                                             ///< Krylov solver and preconditioner controls.
    int field_tag = 81;                                                       ///< MPI tag for exchanging primitive values. Peers must agree.
    int gradient_tag = 82;                                                    ///< MPI tag for exchanging derivatives and limiter factors. Peers must agree.
    bool measure_iteration_time = false;                                      ///< Measures elapsed phase times on each rank.
    transport::compressible::FaceQuadrature quadrature = 
                        transport::compressible::FaceQuadrature::Centroid;    /// Face integration rule used for the inviscid residual.                
    std::optional<TimeOptions> time;                                          ///< Physical-time controls, present for transient runs.

    /// @brief Reports whether convection or viscosity needs the standalone gradient operator.
    /// @return True for viscous fluxes or gradient-based convection reconstruction.
    [[nodiscard]] bool needs_gradients() const noexcept {
        return viscous_enabled || reconstruction.needs_gradients();
    }

    /// @brief Reports whether the primitive fields need boundary slots.
    /// @return True when gradients or limiter bounds use boundary samples.
    [[nodiscard]] bool needs_boundary_samples() const noexcept {
        return needs_gradients() || reconstruction.cell_limiter != transport::compressible::CellLimiter::None;
    }
};

/// @brief Local wall-clock times in seconds. Timings are zero when disabled.
struct IterationTimings {
    double prepare_fields = 0;   ///< Primitive halo, boundary samples, derivatives, limiter factors and their exchange.
    double residual = 0;         ///< Fluxes, physical time term, RHS conversion and residual norms.
    double jacobian = 0;         ///< Assembly, pseudo-time diagonal, status checks and matrix commit.
    double linear_solve = 0;     ///< Linear upload, setup, iteration, solution transfer and residual verification.
    double update_state = 0;     ///< Conservative update and conversion to primitive variables.
    double total = 0;            ///< Complete evaluation and optional update, excluding the callback.
};

/// @brief Reports the residual of the input state and the work done to update it.
struct IterationResult {
    double residual_norm = 0;                        ///< Global Euclidean norm before the update.
    std::optional<int> linear_iterations;            ///< Krylov iterations when a state update was performed.
    transport::euler::AssemblyReport euler;          ///< Local reconstruction and Riemann fallback counts.
    std::array<double, 5> equation_residual_norms{}; ///< Global L2 norms for mass, x/y/z momentum and energy.
    IterationTimings timings;                        ///< Local timings for this evaluation and possible update.
    std::optional<double> linear_residual_norm;      ///< Global true residual when available for the linear update.
};

/// @brief Reports why the pseudo-time iteration stopped and the residual at the returned state.
struct SolveResult {
    int updates = 0;              ///< Number of pseudo-time corrections applied.
    bool converged = false;       ///< Whether the final norm met the configured tolerance.
    double initial_residual = 0;  ///< Global residual norm at the starting state.
    double final_residual = 0;    ///< Global residual norm at the returned state.
};

/// @brief Describes an accepted physical step, including one accepted at the update limit.
struct StepResult {
    double time = 0;                                          ///< Absolute physical time of the returned state.
    transport::compressible::TimeScheme scheme = 
        transport::compressible::TimeScheme::BackwardEuler;   ///< Scheme actually used, including startup.
    SolveResult solve;                                        ///< Convergence and residuals of the inner pseudo-time solve.
};

} // namespace krona::solvers::compressible
