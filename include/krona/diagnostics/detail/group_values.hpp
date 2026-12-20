#pragma once

namespace krona::diagnostics::detail {

/// @brief Holds the values for one group.
/// @tparam Group Layout that sets the number and integer type of the slots.
template<class Group>
struct GroupValues {
    typename Group::value_type values[Group::size]{}; ///< Flags and counters, initially zero.
};

} // namespace krona::diagnostics::detail
