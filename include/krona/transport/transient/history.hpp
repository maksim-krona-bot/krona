#pragma once

#include <krona/fields/pack.hpp>
#include <krona/transport/transient/mass.hpp>

namespace krona::transport::transient {

/// @brief Cell multiplier and field descriptors from the same accepted time level.
/// @tparam Mass Device-callable provider of the multiplier.
/// @tparam Field Readable scalar view, field view or component pack.
template<class Mass, class Field>
struct TimeLevel {
    Mass mass;   ///< Integrated mass for scalar transport or cell volume for a conservative state.
    Field field; ///< Accepted values in owned-cell order, supplied as a view or component pack.
};

namespace detail {

/// @brief Reads a component from any supported input field descriptor.
/// @tparam C Compile-time component index.
/// @tparam Field Readable scalar view, field view or component pack.
/// @param field Field supplying the value.
/// @param cell Local index of the owned cell.
/// @return Component value at `cell` from `field`.
template<std::size_t C, class Field>
KOKKOS_INLINE_FUNCTION decltype(auto) field_value(const Field& field, std::size_t cell) {
    if constexpr (Kokkos::is_view<Field>::value) return field(cell);
    else if constexpr (requires { field.template get<C>(cell); }) return field.template get<C>(cell);
    else return field(cell, static_cast<int>(C));
}

/// @brief Terminates the compile-time sequence of accepted levels.
struct NoHistory {
    static constexpr std::size_t size = 0; ///< Number of levels in an empty tail.

    /// @brief Ends the recursion that fills the accepted time coefficients.
    /// @tparam Real Arithmetic type of the time term.
    /// @tparam J Index after the last accepted weight.
    /// @tparam Array Array type for derivative weights and accepted coefficients.
    /// @tparam Flags Writable view of the batch diagnostics.
    /// @param cell Owned cell whose history is being read.
    /// @param weights Derivative weights, starting at the new time.
    /// @param result Output array of signed weight times multiplier.
    /// @param flags Diagnostics for the open batch.
    template<class Real, std::size_t J, class Array, class Flags>
    KOKKOS_INLINE_FUNCTION void scales([[maybe_unused]] std::size_t cell, [[maybe_unused]] const Array& weights,
                                        [[maybe_unused]] Array& result, [[maybe_unused]] Flags flags) const {}

    /// @brief Returns the zero contribution of an empty history tail.
    /// @tparam C Component index in equation order.
    /// @tparam J Index after the last accepted weight.
    /// @tparam Real Arithmetic type of the time term.
    /// @tparam Array Array of signed weight times multiplier.
    /// @tparam Flags Writable view of the batch diagnostics.
    /// @param cell Owned cell whose history is being read.
    /// @param scales Signed coefficients for the accepted levels.
    /// @param flags Diagnostics for the open batch.
    /// @return Zero contribution from the empty tail.
    template<std::size_t C, std::size_t J, class Real, class Array, class Flags>
    KOKKOS_INLINE_FUNCTION Real rhs([[maybe_unused]] std::size_t cell, [[maybe_unused]] const Array& scales,
                                     [[maybe_unused]] Flags flags) const { return Real{0}; }
};

/// @brief Stores the newest remaining level ahead of the rest of the accepted history.
/// @tparam Level Field and multiplier descriptors for this accepted level.
/// @tparam Tail Older accepted levels, ending in NoHistory.
template<class Level, class Tail>
struct History {
    static constexpr std::size_t size = Tail::size + 1; ///< Number of accepted levels in this descriptor.
    Level level;                                        ///< Newest accepted level in this part of the sequence.
    Tail tail;                                          ///< Earlier accepted descriptors in descending time order.

    /// @brief Reads the multiplier once per cell and level for all equation components.
    /// @tparam Real Arithmetic type of the time term.
    /// @tparam J Index of this level in the derivative weights, starting at one.
    /// @tparam Array Array type for derivative weights and accepted coefficients.
    /// @tparam Flags Writable view of the batch diagnostics.
    /// @param cell Local index of the owned cell.
    /// @param weights Derivative weights, starting at the new time.
    /// @param result Output array filled with -w[j]*m[j] for the accepted levels.
    /// @param flags Diagnostics for the open batch.
    template<class Real, std::size_t J, class Array, class Flags>
    KOKKOS_INLINE_FUNCTION void scales(std::size_t cell, const Array& weights, Array& result, Flags flags) const {
        result[J] = -weights[J] * read_mass<Real>(level.mass, cell, flags);
        tail.template scales<Real, J + 1>(cell, weights, result, flags);
    }

    /// @brief Accumulates this level and earlier levels into one RHS component.
    /// @tparam C Component index in equation order.
    /// @tparam J Index of this level in the derivative weights, starting at one.
    /// @tparam Real Arithmetic type of the time term.
    /// @tparam Array Array of signed weight times multiplier.
    /// @tparam Flags Writable view of the batch diagnostics.
    /// @param cell Local index of the owned cell.
    /// @param scales Precomputed -w[j]*m[j] for the accepted levels.
    /// @param flags Diagnostics for the open batch.
    /// @return Known contribution from this level and its tail.
    template<std::size_t C, std::size_t J, class Real, class Array, class Flags>
    KOKKOS_INLINE_FUNCTION Real rhs(std::size_t cell, const Array& scales, Flags flags) const {
        const Real value = static_cast<Real>(field_value<C>(level.field, cell));
        if (!Kokkos::isfinite(value)) {
            flags.set(Diagnostic::BadState);
            return Real{0};
        }
        return scales[J] * value + tail.template rhs<C, J + 1, Real>(cell, scales, flags);
    }
};
} // namespace detail

/// @brief Returns an empty history descriptor.
/// @return `NoHistory` sentinel terminating a history sequence.
inline auto time_history() { return detail::NoHistory{}; }

/// @brief Binds accepted levels newest first. Keep their backing allocations alive through assembly.
/// @tparam Level Descriptor type of the newest supplied level.
/// @tparam Rest Descriptor types of the older levels in descending time order.
/// @param level Most recent supplied level.
/// @param rest Older accepted levels.
/// @return Typed history descriptor with one entry per accepted input.
template<class Level, class... Rest>
auto time_history(Level level, Rest... rest) {
    auto tail = time_history(rest...);
    return detail::History<Level, decltype(tail)>{level, tail};
}

} // namespace krona::transport::transient
