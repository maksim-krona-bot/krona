#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/numerics/face_quadrature/scheme.hpp>
#include <krona/numerics/gradient/options.hpp>
#include <krona/numerics/reconstruction/options.hpp>
#include <krona/numerics/time/scheme.hpp>
#include <krona/transport/incompressible/compatibility_options.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>
#include <array>

namespace krona::solvers::incompressible {

/// @brief Selects CG with AMG for the symmetric pressure-correction system.
/// @return Pressure controls with the common iteration and tolerance defaults.
[[nodiscard]] inline linalg::SolverOptions default_pressure_solver() {
    linalg::SolverOptions options;
    options.method = "CG";
    options.preconditioner = "AMG";
    return options;
}

/// @brief Numerical controls for the constant-density segregated SIMPLE solver.
/// @details Scoped to constant density (`d(rho)/dt = 0`) on a single connected mesh domain.
/// All MPI tags must be nonnegative and pairwise distinct across ranks. On nonorthogonal meshes,
/// set `nonorthogonal_correction = true` and `diffusion_geometry.require_orthogonal = false`.
struct Options {
    double density = 1.0;                                                  ///< Constant positive fluid density `rho`.
    bool convection = true;                                                ///< Assemble the momentum convection operator.
    bool transpose_viscous = false;                                        ///< Add explicit `div(tau - mu * grad(u))` for variable viscosity.
    double bulk_viscosity = 0.0;                                           ///< Bulk viscosity `zeta >= 0` used only when `transpose_viscous` is enabled.
    bool nonorthogonal_correction = false;                                 ///< Apply explicit nonorthogonal diffusion corrections to momentum and `p'`.
    int nonorthogonal_correctors = 0;                                      ///< Extra Poisson RHS corrector passes when `nonorthogonal_correction` is enabled.
    transport::scalar::diffusion::DiffusionOptions diffusion_geometry;     ///< Distance and orthogonality checks for diffusion stencils.
    numerics::gradient::Options gradient;                                  ///< Cell gradient scheme shared by pressure and velocity derivatives.
    numerics::reconstruction::Options reconstruction;                      ///< Face reconstruction and limiter settings for momentum convection.
    numerics::face_quadrature::Scheme convection_quadrature 
            = numerics::face_quadrature::Scheme::Centroid;                 ///< Integration rule for momentum convection (`Centroid` only).
    numerics::time::Scheme time_scheme = numerics::time::Scheme::Steady;   ///< `Steady`, `BackwardEuler`, or `Bdf2` time discretization.
    double time_step = 0.01;                                               ///< Fixed physical step size for transient runs.
    double velocity_relaxation = 0.7;                                      ///< Implicit Patankar under-relaxation factor `alpha_u` in `(0, 1]`.
    double pressure_relaxation = 0.3;                                      ///< Pressure update under-relaxation factor `alpha_p` in `(0, 1]`.
    int max_iterations = 200;                                              ///< Maximum SIMPLE outer iterations per steady solve or transient step.
    double momentum_tolerance = 1.0e-8;                                    ///< Relative stopping target for the total momentum delta-form residual.
    double continuity_tolerance = 1.0e-8;                                  ///< Relative stopping target for the pre-correction continuity residual.
    double absolute_tolerance = 0.0;                                       ///< Absolute residual floor combined via `max(abs_tol, rel_tol * ref)`.
    bool transient_rhie_chow_lag = true;                                   ///< Include Choi/Majumdar transient history lag terms in Rhie-Chow fluxes.
    bool extrapolate_inlet_pressure = true;                                ///< Linearly extrapolate static `p` to `VelocityInlet` slots when using the default pressure BC projection.
    transport::incompressible::CompatibilityOptions compatibility;         ///< Pure-Neumann compatibility tolerances (outer-boundary check also allows `4 * max(eps<Real>, eps<Storage>)` boundary-flux rounding; RHS assembly roundoff is bounded in `SolverReal`/`AccumulationReal`).
    linalg::SolverOptions momentum_linear{};                               ///< Krylov solver controls for the shared momentum matrix.
    linalg::SolverOptions pressure_linear = default_pressure_solver();     ///< Krylov solver controls for the SPD pressure-correction matrix.

    // Distinct caller-supplied MPI halo tags (all must be nonnegative and pairwise distinct).
    int velocity_tag = 91;                                                 ///< MPI tag for exchanging `(u_x, u_y, u_z)`.
    int pressure_tag = 92;                                                 ///< MPI tag for exchanging static pressure `p`.
    int pressure_correction_tag = 93;                                      ///< MPI tag for exchanging pressure correction `p'`.
    int diffusivity_tag = 94;                                              ///< MPI tag for exchanging momentum coefficient ratio `d_P`.
    int pressure_gradient_tag = 95;                                        ///< MPI tag for exchanging cell pressure gradient `grad(p)`.
    int pressure_correction_gradient_tag = 96;                             ///< MPI tag for exchanging `grad(p')` across nonorthogonal passes.
    int velocity_derivative_tag = 97;                                      ///< MPI tag for exchanging `grad(u)`, quadratic fits, and limiters.
    int pressure_pin_tag = 98;                                             ///< MPI tag for building the pure-Neumann pressure pin mask.

    /// @brief Reports whether momentum convection uses a high-order face reconstruction.
    /// @return True when convection is enabled and reconstruction is not `Upwind`.
    [[nodiscard]] bool reconstructs() const noexcept {
        return convection && reconstruction.reconstructs();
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
};

} // namespace krona::solvers::incompressible
