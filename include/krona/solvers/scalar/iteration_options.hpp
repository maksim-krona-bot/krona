#pragma once

namespace krona::solvers::scalar {

/// @brief Controls successive outer updates of the field.
struct IterationOptions {
    int iterations = 1;    ///< Number of outer updates.
    double relaxation = 1; ///< Fraction of the proposed update applied each time, in (0, 1].
};

} // namespace krona::solvers::scalar
