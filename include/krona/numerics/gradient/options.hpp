#pragma once

namespace krona::numerics::gradient {

/// @brief Selects how the operator computes one gradient per owned cell.
enum class Scheme {
    GreenGaussCell,  ///< Each cell gathers contributions from its faces.
    GreenGaussFace,  ///< Each face adds to the selected owned cells it touches.
    LeastSquaresFace ///< Each cell fits its gradient to samples across its faces.
};

/// @brief Chooses how Green-Gauss interpolates the value on an interior face.
enum class Interpolation {
    Arithmetic,      ///< Uses the mean of the owner and neighbour values.
    AuxiliaryWeights ///< Uses the owner weight stored in FaceInterpolationWeights.
};

/// @brief Numerical settings for building and applying a gradient operator.
struct Options {
    Scheme scheme = Scheme::LeastSquaresFace;                ///< Algorithm used to compute cell gradients.
    Interpolation interpolation = Interpolation::Arithmetic; ///< Interior-face interpolation mode for Green-Gauss.
    double pivot_tolerance = 1.0e-12;                        ///< Relative Cholesky pivot threshold for a 3D least-squares stencil.
};

} // namespace krona::numerics::gradient
