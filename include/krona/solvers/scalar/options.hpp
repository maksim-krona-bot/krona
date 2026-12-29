#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/transport/scalar/config.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>

#include <vector>

namespace krona::solvers::scalar {

/// @brief Numerical settings for a single scalar equation.
struct Options {
    bool convection = true;                                              ///< Assemble the convection operator.
    bool diffusion = true;                                               ///< Assemble the diffusion operator.
    bool nonorthogonal_correction = false;                               ///< Apply the explicit diffusion correction.
    transport::scalar::diffusion::DiffusionOptions diffusion_geometry;   ///< Distance and orthogonality controls for the diffusion face stencil.
    numerics::gradient::Options gradient;                                ///< Gradient scheme and its numerical settings.
    transport::scalar::ReconstructionOptions reconstruction;             ///< Convection trace and limiter settings.
    transport::scalar::FaceQuadrature convection_quadrature = 
                        transport::scalar::FaceQuadrature::Centroid;     ///< Face integration rule for convection.
    transport::scalar::TimeScheme time_scheme = 
                        transport::scalar::TimeScheme::BackwardEuler;    ///< Steady, backward Euler or BDF2 time treatment.
    double time_step = 0.01;                                             ///< Fixed transient step size.
    transport::scalar::IterationOptions outer;                           ///< Update count and relaxation for each solve.
    linalg::SolverOptions linear;                                        ///< Controls for the frozen linear system.
    int field_tag = 71;                                                  ///< MPI tag for exchanging the unknown.
    int gradient_tag = 72;                                               ///< MPI tag for exchanging derivatives and limiter factors.

    /// @brief Reports whether convection uses a high-order face profile.
    /// @return True when convection is enabled and uses more than upwind.
    [[nodiscard]] bool reconstructs() const noexcept {
        return convection && reconstruction.method != transport::scalar::ReconstructionMethod::Upwind;
    }

    /// @brief Reports whether the implicit right-hand side needs deferred updates.
    /// @return True for corrected diffusion or reconstructed convection.
    [[nodiscard]] bool deferred() const noexcept { return nonorthogonal_correction || reconstructs(); }
};

/// @brief What happened in one nonlinear update.
/// @tparam Real Type used for physical time.
template<class Real>
struct IterationResult {
    Real time;                          ///< Time used for the current trial.
    AccumulationReal residual;          ///< Global L2 norm of the balance before the update.
    LocalIndex linear_iterations;       ///< Iterations spent solving for the increment.
};

/// @brief Result of one steady solve or accepted transient step.
/// @tparam Real Type of the physical time reported by the solver.
template<class Real>
struct StepResult {
    Real time = 0;                      ///< Physical time at which the coefficients were evaluated.
    std::vector<int> linear_iterations; ///< Linear iteration count for each outer update.
};

} // namespace krona::solvers::scalar
