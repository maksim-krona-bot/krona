#pragma once

#include <krona/execution/types.hpp>

namespace krona::transport::turbulence::sa {

/// @brief Coefficients of the standard SA-neg model, including ft2.
/// @tparam R Floating-point type used to evaluate the model.
template<class R = ComputeReal>
struct Constants {
    static constexpr R sigma = R{2} / R{3};            ///< Sets the diffusion rate.
    static constexpr R kappa = static_cast<R>(0.41);   ///< Von Karman constant.
    static constexpr R cb1 = static_cast<R>(0.1355);   ///< Production coefficient.
    static constexpr R cb2 = static_cast<R>(0.622);    ///< Weight of the squared gradient.
    static constexpr R cv1 = static_cast<R>(7.1);      ///< Controls how quickly eddy viscosity grows.
    static constexpr R cv2 = static_cast<R>(0.7);      ///< Where the modified rotation rate changes branch.
    static constexpr R cv3 = static_cast<R>(0.9);      ///< Limits the decrease in the rotation rate.
    static constexpr R cw2 = static_cast<R>(0.3);      ///< Shapes the wall function near r = 1.
    static constexpr R cw3 = R{2};                     ///< Limits the wall function at large r.
    static constexpr R ct3 = static_cast<R>(1.2);      ///< Value of ft2 at zero.
    static constexpr R ct4 = static_cast<R>(0.5);      ///< Controls how fast ft2 decays.
    static constexpr R cn1 = R{16};                    ///< Sets the diffusion law for negative values.
    static constexpr R r_max = R{10};                  ///< Upper bound for the wall function argument.

    static constexpr R cb1_over_kappa2 = cb1 / (kappa * kappa);         ///< Part shared by both wall terms.
    static constexpr R cw1 = cb1_over_kappa2 + (R{1} + cb2) / sigma;    ///< Wall destruction coefficient.
};

} // namespace krona::transport::turbulence::sa
