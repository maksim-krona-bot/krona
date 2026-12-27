#pragma once

#include <krona/config.hpp>

#include <algorithm>
#include <limits>

namespace krona::transport::incompressible {

/// @brief Tolerances and failure policy for the global pure-Neumann RHS compatibility check.
/// @details Compatibility requires `|sum(rhs)| <= absolute_tolerance + relative_tolerance * scale`.
/// If `rhs` or `mass_flux` uses narrower storage than `AccumulationReal` (such as `StorageReal` in `MIXED`),
/// size `relative_tolerance` to match that narrower storage precision.
struct CompatibilityOptions {
    AccumulationReal relative_tolerance =
        std::max(static_cast<AccumulationReal>(1.0e-10),
                 static_cast<AccumulationReal>(1024) * std::numeric_limits<AccumulationReal>::epsilon()); ///< Relative tolerance against `scale`.
    AccumulationReal absolute_tolerance = AccumulationReal{0};                                               ///< Absolute tolerance on global imbalance.
    bool fail_on_incompatible = true;                                                                        ///< Abort cleanly via `mpi::fatal` when incompatible.
};

} // namespace krona::transport::incompressible
