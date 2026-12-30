#pragma once

namespace krona::numerics::reconstruction {

/// @brief Selects how convection reconstructs a field at a face.
enum class Method { FirstOrder, Linear, MusclKappa, Tvd, Quadratic };

/// @brief Chooses the slope-ratio limiter for TVD reconstruction.
enum class RatioLimiter { Minmod, Superbee, MonotonizedCentral, VanLeer, VanAlbada, Koren };

/// @brief Chooses whether and how to bound high-order face values using nearby cell values.
enum class CellLimiter { None, BarthJespersen, Venkatakrishnan };

/// @brief Options for reconstructing face values from the cell field.
struct Options {
    Method method = Method::FirstOrder;                       ///< Reconstruction used for convection.
    RatioLimiter tvd_limiter = RatioLimiter::VanLeer;         ///< Slope-ratio limiter used by TVD.
    double kappa = 1.0 / 3.0;                                 ///< Blend parameter for the MUSCL kappa scheme.
    bool skew_correction = true;                              ///< Enable skew correction for MUSCL kappa or TVD.
    CellLimiter cell_limiter = CellLimiter::None;             ///< Limiter applied to the high-order cell reconstruction.
    double regularization = 0;                                ///< Venkatakrishnan epsilon, in the units of the reconstructed field.

    /// @brief Reports whether the method uses a higher-order face trace.
    /// @return True for every method above first order.
    [[nodiscard]] bool reconstructs() const noexcept { return method != Method::FirstOrder; }
};

} // namespace krona::numerics::reconstruction
