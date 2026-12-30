#pragma once

#include <krona/solvers/scalar/options.hpp>

namespace krona::solvers::incompressible {

/// @brief Options for coupling an optional constant-`cp` energy equation (`T`) via `solvers::scalar`.
struct ThermalOptions {
    double heat_capacity = 1.0;        ///< Constant positive specific heat capacity `c_p`.
    solvers::scalar::Options scalar{}; ///< Underlying scalar solver controls (uses tags 101 and 102 by default).

    /// @brief Constructs defaults with MPI tags distinct from `Options`.
    ThermalOptions() {
        scalar.time_scheme = numerics::time::Scheme::Steady;
        scalar.field_tag = 101;
        scalar.gradient_tag = 102;
    }
};

} // namespace krona::solvers::incompressible
