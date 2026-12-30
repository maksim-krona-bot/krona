#pragma once

namespace krona::numerics::riemann {

/// @brief Selects the numerical flux for a Riemann problem.
enum class Method { Hllc, Hll, Rusanov, Roe };

} // namespace krona::numerics::riemann
