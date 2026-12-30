#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/numerics/face_quadrature/scheme.hpp>
#include <krona/numerics/gradient/options.hpp>
#include <krona/numerics/reconstruction/options.hpp>
#include <krona/numerics/time/scheme.hpp>
#include <krona/numerics/riemann/method.hpp>
#include <krona/solvers/compressible/pseudo_time_options.hpp>
#include <optional>

namespace krona::solvers::compressible {

/// @brief Fixed-step physical-time controls for a transient flow solve.
struct TimeOptions {
    numerics::time::Scheme scheme = numerics::time::Scheme::BackwardEuler; ///< Implicit derivative formula.
    double dt = 0.01;                                                      ///< Physical time increment used by advance().
};

/// @brief Numerical controls for the compressible equations.
struct Options {
    bool viscous_enabled = false;                                          ///< Adds viscous momentum and energy fluxes when enabled.
    double bulk_viscosity = 0;                                             ///< Bulk viscosity used by the viscous operator.
    numerics::riemann::Method flux = numerics::riemann::Method::Hllc;      ///< Riemann flux for the Euler residual.
    numerics::reconstruction::Options reconstruction;                      ///< Face reconstruction method and limiter settings.
    numerics::gradient::Options gradient;                                  ///< Standalone cell gradient scheme and its controls.
    PseudoTimeOptions pseudo_time;                                         ///< CFL, relaxation and stopping criteria for corrections.
    linalg::SolverOptions linear;                                          ///< Krylov solver and preconditioner controls.
    int field_tag = 81;                                                    ///< MPI tag for exchanging primitive values. Peers must agree.
    int gradient_tag = 82;                                                 ///< MPI tag for exchanging derivatives and limiter factors. Peers must agree.
    bool measure_iteration_time = false;                                   ///< Measures elapsed phase times on each rank.
    numerics::face_quadrature::Scheme quadrature 
            = numerics::face_quadrature::Scheme::Centroid;                 ///< Face integration rule used for the inviscid residual.
    std::optional<TimeOptions> time;                                       ///< Physical-time controls, present for transient runs.
};

} // namespace krona::solvers::compressible
