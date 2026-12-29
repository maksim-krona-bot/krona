#pragma once

#include <krona/diagnostics/device_errors.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/transport/turbulence/model.hpp>

namespace krona::transport::turbulence {

/// @brief Diagnostics shared by local closures. The balance operator checks integrated sources.
enum class Error {
    Flow,        ///< Invalid density, molecular viscosity or velocity gradient.
    State,       ///< Model-specific admissibility condition failed.
    Viscosity,   ///< Eddy viscosity is negative or nonfinite.
    Diffusivity, ///< Equation diffusivity is negative or nonfinite.
    Count        ///< Number of slots.
};

/// @brief Identifies the failing model when several closures share one batch.
/// @tparam M Closure defining admissibility and optionally a host state error message.
template<Model M>
struct DiagnosticGroup : diagnostics::Layout<Error::Count> {
    /// @brief Checks the completed batch on the host.
    /// @tparam Read Host reader of this group's slots.
    /// @param read Flags copied by diagnostics::Status.
    template<class Read>
    static void check(Read read) {
        mpi::require(!read(Error::Flow), "Turbulence: invalid flow data");
        if constexpr (requires { M::state_error; })
            mpi::require(!read(Error::State), M::state_error);
        else
            mpi::require(!read(Error::State), "Turbulence: inadmissible model state");
        mpi::require(!read(Error::Viscosity), "Turbulence: invalid eddy viscosity");
        mpi::require(!read(Error::Diffusivity), "Turbulence: invalid equation diffusivity");
    }
};

/// @brief Checks shared flow requirements and delegates all model constraints, including wall distance.
/// @tparam M Local turbulence closure.
/// @tparam Errors DeviceErrors for this model or a compatible diagnostic handler.
/// @param model,flow,state Closure, local flow and turbulence data.
/// @param errors Records the failure for the current batch.
/// @return True if local evaluation may proceed.
template<Model M, class Errors>
KOKKOS_INLINE_FUNCTION bool check_inputs(const M& model, const FlowState<typename M::real_type>& flow,
                                         const typename M::State& state, const Errors& errors) {
    using R = typename M::real_type;
    if (!Kokkos::isfinite(flow.density) || !(flow.density > R{0}) ||
        !Kokkos::isfinite(flow.dynamic_viscosity) || flow.dynamic_viscosity < R{0} ||
        !numerics::viscous::isfinite(flow.velocity_gradient)) {
        errors.fail(Error::Flow, "Turbulence: invalid flow data");
        return false;
    }
    if (!model.admissible(flow, state)) {
        errors.fail(Error::State, "Turbulence: inadmissible model state");
        return false;
    }
    return true;
}

/// @brief Checks a nonnegative coefficient, including a vanishing wall contribution.
/// @tparam Real Precision of the value to check, possibly after conversion to storage precision.
/// @tparam Errors Diagnostic handler accepting Error slots.
/// @param value Eddy viscosity or a diffusion coefficient.
/// @param slot Error::Viscosity or Error::Diffusivity.
/// @param errors Records the failure for the current batch.
template<class Real, class Errors>
KOKKOS_INLINE_FUNCTION bool check_coefficient(Real value, Error slot, const Errors& errors) {
    if (Kokkos::isfinite(value) && value >= Real{0}) return true;
    errors.fail(slot, "Turbulence: negative or nonfinite coefficient");
    return false;
}

} // namespace krona::transport::turbulence
