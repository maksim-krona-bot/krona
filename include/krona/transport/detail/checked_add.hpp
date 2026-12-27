#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace krona::transport::detail {

/// @brief Adds a contribution to storage owned by this work item.
/// An invalid contribution or sum sets BadSystem and leaves this entry as it was.
/// @tparam Value Scalar type of the destination.
/// @tparam Real Arithmetic type of the contribution.
/// @tparam Flags Writable view of the batch diagnostics.
/// @param destination Matrix coefficient, RHS component or residual component to increment.
/// @param increment Contribution before conversion to destination precision.
/// @param flags Flags for the open batch.
template<class Value, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void add_checked(Value& destination, Real increment, Flags flags) {
    const auto value = static_cast<Value>(increment);
    const Value result = destination + value;
    if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(value) || !Kokkos::isfinite(result)) {
        flags.set(Flags::slot_type::BadSystem);
        return;
    }
    destination = result;
}

/// @brief Adds an increment to an entry owned by this thread.
/// An invalid increment, conversion or sum sets BadSystem and leaves the entry as it was.
/// @tparam View Writable rank-one view of output entries.
/// @tparam Real Arithmetic type of the incoming increment.
/// @tparam Flags Device flags whose slot type includes BadSystem.
/// @param view Output storage.
/// @param i Entry to update.
/// @param increment Contribution to add.
/// @param flags Shared flags for the open batch.
template<class View, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void add_checked(View view, std::size_t i, Real increment, Flags flags) {
    add_checked(view(i), increment, flags);
}

/// @brief Adds an increment atomically when several threads can update the same entry.
/// The returned old value lets us check the exact addition performed by this thread.
/// A nonfinite sum sets BadSystem after the atomic update.
/// @tparam View Writable rank-one view of output entries.
/// @tparam Real Arithmetic type of the incoming increment.
/// @tparam Flags Device flags whose slot type includes BadSystem.
/// @param view Output storage.
/// @param i Entry to update.
/// @param increment Contribution to add.
/// @param flags Shared flags for the open batch.
template<class View, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void atomic_add_checked(View view, std::size_t i, Real increment, Flags flags) {
    using Value = typename View::non_const_value_type;
    const Value value = static_cast<Value>(increment);
    if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(value)) {
        flags.set(Flags::slot_type::BadSystem);
        return;
    }
    const Value previous = Kokkos::atomic_fetch_add(&view(i), value);
    if (!Kokkos::isfinite(previous + value)) flags.set(Flags::slot_type::BadSystem);
}

} // namespace krona::transport::detail
