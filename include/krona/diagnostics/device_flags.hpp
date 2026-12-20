#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace krona::diagnostics {

/// @brief Writes a group's shared flags and counters from a kernel.
/// @tparam Group Layout that names the slots and sets their integer type.
/// @details Keep the status alive until the kernels finish. Pass valid slot names from this group.
template<class Group>
struct DeviceFlags {
    using slot_type = typename Group::slot_type;   ///< Enum type used to select a slot.
    using value_type = typename Group::value_type; ///< Integer stored in each slot.

    value_type* values;                            ///< Address of the first slot in the status buffer.

    /// @brief Atomically sets a flag to one.
    /// @param slot Flag to set.
    KOKKOS_INLINE_FUNCTION void set(slot_type slot) const noexcept {
        Kokkos::atomic_exchange(values + static_cast<std::size_t>(slot), value_type{1});
    }

    /// @brief Atomically adds to a counter.
    /// @param slot Counter to update.
    /// @param increment Amount to add. Choose a slot type wide enough to hold the total.
    KOKKOS_INLINE_FUNCTION void add(slot_type slot, value_type increment = value_type{1}) const noexcept {
        Kokkos::atomic_add(values + static_cast<std::size_t>(slot), increment);
    }
};

} // namespace krona::diagnostics
