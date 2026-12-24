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

    /// @brief Reports whether the standalone gradient operator is needed.
    /// @return True for nonorthogonal diffusion correction or gradient-based reconstruction.
    [[nodiscard]] bool needs_gradients() const noexcept {
        return nonorthogonal_correction ||
               (reconstructs() && reconstruction.method != transport::scalar::ReconstructionMethod::Quadratic);
    }
};

/// @brief Result of one steady solve or accepted transient step.
/// @tparam Real Type of the physical time reported by the solver.
template<class Real>
struct StepResult {
    Real time = 0;                      ///< Physical time at which the coefficients were evaluated.
    std::vector<int> linear_iterations; ///< Linear iteration count for each outer update.
};

} // namespace krona::solvers::scalar
