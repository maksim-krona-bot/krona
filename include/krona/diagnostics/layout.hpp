#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace krona::diagnostics {

/// @brief Defines the names, number and integer type of a group's slots.
/// @tparam Count Enum value one past the last slot. Slot numbers start at zero and have no gaps.
/// @tparam Value Writable integer type supported by the Kokkos atomic operations used by the group.
template<auto Count, std::integral Value = std::uint32_t> requires std::is_enum_v<decltype(Count)>
struct Layout {
    static_assert(static_cast<std::underlying_type_t<decltype(Count)>>(Count) > 0,
                  "A diagnostic group must have at least one slot");
    static_assert(std::is_same_v<Value, std::remove_cv_t<Value>> && !std::is_same_v<Value, bool>,
                  "Diagnostic slots require a writable integer type other than bool");

    using slot_type = decltype(Count);                                      ///< Enum type used to select a slot.
    using value_type = Value;                                               ///< Integer stored in each slot.
    static constexpr std::size_t size = static_cast<std::size_t>(Count);    ///< Number of slots in the group.
};

} // namespace krona::diagnostics
