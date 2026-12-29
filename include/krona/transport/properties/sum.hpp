#pragma once

#include <krona/transport/properties/detail/validation.hpp>
#include <krona/transport/properties/types.hpp>

namespace krona::transport::properties {

/// @brief Adds independently evaluated contributions to viscosity and conductivity.
/// @tparam First,Second Property policies returning Coefficients<Real> for the same state.
template<class First, class Second>
struct Sum {
    First first;   ///< First contribution with its own conductivity law.
    Second second; ///< Second contribution with its own conductivity law.

    /// @brief Runs both optional parameter checks on the host.
    void validate() const noexcept {
        detail::validate(first);
        detail::validate(second);
    }

    /// @brief Preserves an invalid contribution even when the sum would be positive.
    /// @tparam Real Arithmetic type used by both policies.
    /// @tparam State Local data required by the two policies.
    /// @param state Shared input at the evaluation point.
    template<class Real = ComputeReal, class State>
    KOKKOS_INLINE_FUNCTION Coefficients<Real> evaluate(const State& state) const {
        const auto a = first.template evaluate<Real>(state);
        if (!a.valid()) return a;
        const auto b = second.template evaluate<Real>(state);
        if (!b.valid()) return b;
        return {a.dynamic_viscosity + b.dynamic_viscosity, a.thermal_conductivity + b.thermal_conductivity};
    }

    /// @brief Evaluates both contributions in ComputeReal.
    /// @tparam State Local property input.
    /// @param state Shared input at the evaluation point.
    template<class State>
    KOKKOS_INLINE_FUNCTION auto operator()(const State& state) const { return evaluate<>(state); }
};

} // namespace krona::transport::properties
