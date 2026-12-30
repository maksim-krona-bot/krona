#pragma once

namespace krona::solvers::compressible {

/// @brief Local pseudo-time step, update relaxation and global residual stopping criteria.
struct PseudoTimeOptions {
    double cfl = 1.0;                         ///< CFL number used for local pseudo-time steps.
    double relaxation = 1.0;                  ///< Fraction of each correction applied to the state.
    double absolute_tolerance = 1e-8;         ///< Absolute residual target.
    double relative_tolerance = 1e-8;         ///< Relative residual target.
    int maximum_iterations = 200;             ///< Maximum updates per steady solve or physical step.
};

} // namespace krona::solvers::compressible
