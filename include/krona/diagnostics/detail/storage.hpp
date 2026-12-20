#pragma once

#include <krona/diagnostics/detail/group_values.hpp>

namespace krona::diagnostics::detail {

/// @brief Holds all groups in one object so they can be reset or copied together.
/// @tparam Groups Distinct layouts. Each gets its own array.
template<class... Groups>
struct Storage : GroupValues<Groups>... {};

} // namespace krona::diagnostics::detail
