#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/numerics/face_quadrature/scheme.hpp>
#include <krona/numerics/gradient/options.hpp>
#include <krona/numerics/reconstruction/options.hpp>
#include <krona/numerics/time/scheme.hpp>
#include <krona/solvers/scalar/iteration_options.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>

namespace krona::solvers::scalar {

/// @brief Numerical settings for a single scalar equation.
struct Options {
    bool convection = true;                                                ///< Assemble the convection operator.
    bool diffusion = true;                                                 ///< Assemble the diffusion operator.
    bool nonorthogonal_correction = false;                                 ///< Apply the explicit diffusion correction.
    transport::scalar::diffusion::DiffusionOptions diffusion_geometry;     ///< Distance and orthogonality controls for the diffusion face stencil.
    numerics::gradient::Options gradient;                                  ///< Gradient scheme and its numerical settings.
    numerics::reconstruction::Options reconstruction;                      ///< Convection trace and limiter settings.
    numerics::face_quadrature::Scheme convection_quadrature 
            = numerics::face_quadrature::Scheme::Centroid;                 ///< Face integration rule for convection.
    numerics::time::Scheme time_scheme 
            = numerics::time::Scheme::BackwardEuler;                       ///< Steady, backward Euler or BDF2 time treatment.
    double time_step = 0.01;                                               ///< Fixed transient step size.
    IterationOptions outer;                                                ///< Update count and relaxation for each solve.
    linalg::SolverOptions linear;                                          ///< Controls for the frozen linear system.
    int field_tag = 71;                                                    ///< MPI tag for exchanging the unknown.
    int gradient_tag = 72;                                                 ///< MPI tag for exchanging derivatives and limiter factors.

    /// @brief Reports whether convection uses a high-order face profile.
    /// @return True when convection is enabled and uses more than upwind.
    [[nodiscard]] bool reconstructs() const noexcept {
        return convection && reconstruction.reconstructs();
    }

    /// @brief Reports whether the implicit right-hand side needs deferred updates.
    /// @return True for corrected diffusion or reconstructed convection.
    [[nodiscard]] bool deferred() const noexcept { return nonorthogonal_correction || reconstructs(); }
};

} // namespace krona::solvers::scalar
