#pragma once

#include <krona/numerics/gradient/correction.hpp>

#include <type_traits>

namespace krona::transport::detail {

/// @brief True when `C` is a gradient correction policy rather than `NoCorrection`.
/// @tparam C Correction policy type used by a transport operator.
template<class C>
inline constexpr bool corrected = !std::is_same_v<std::remove_cvref_t<C>, numerics::gradient::NoCorrection>;

} // namespace krona::transport::detail
