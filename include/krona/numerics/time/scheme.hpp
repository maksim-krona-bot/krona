#pragma once

namespace krona::numerics::time {

/// @brief Selects steady assembly or an implicit physical-time derivative.
enum class Scheme { Steady, BackwardEuler, Bdf2 };

} // namespace krona::numerics::time
