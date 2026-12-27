#pragma once

#include <krona/math/static_matrix.hpp>

namespace krona::math {

/// @brief Square block for the five compressible flow variables.
/// @tparam Real Storage scalar.
template<class Real>
using Matrix5 = StaticMatrix<Real, 5>;

} // namespace krona::math
