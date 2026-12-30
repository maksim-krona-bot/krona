#pragma once

#include <krona/config.hpp>
#include <krona/solvers/scalar/options.hpp>

namespace krona::solvers::turbulence {

/// @brief Controls for one scalar equation coupled to the flow.
struct Options {
    scalar::Options scalar;                                                     ///< Linear solve, discretization, time and relaxation.
    AccumulationReal relative_tolerance = static_cast<AccumulationReal>(1.e-6); ///< Fraction of the largest residual in this solve.
    AccumulationReal absolute_tolerance = 0;                                    ///< Absolute tolerance in integrated source units.

    /// @brief Defaults to steady flow with dedicated halo tags.
    Options() {
        scalar.time_scheme = numerics::time::Scheme::Steady;
        scalar.field_tag = 111;
        scalar.gradient_tag = 112;
    }
};

} // namespace krona::solvers::turbulence
