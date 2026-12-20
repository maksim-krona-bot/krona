#pragma once

#include <krona/mpi/error.hpp>
#include <krona/thermodynamics/state.hpp>

#include <cmath>

namespace krona::thermodynamics {

/// @brief Calorically perfect ideal gas with constant specific heats.
/// @tparam Real Floating-point type used to store parameters and compute cv() and cp().
/// @details Set the parameters, then call validate() on the host before using the model.
/// Evaluation methods deduce the scalar type S from their arguments and return results in S.
template <class Real = ComputeReal> 
struct IdealGas {
    Real gamma = static_cast<Real>(1.4);           ///< Ratio of specific heats, cp / cv (must be > 1).
    Real gas_constant = static_cast<Real>(287.05); ///< Specific gas constant R (must be > 0).
    Real reference_temperature = 1;                ///< Reference temperature T_ref where entropy is zero (must be > 0).
    Real reference_pressure = 1;                   ///< Reference pressure p_ref where entropy is zero (must be > 0).

    /// @brief Checks on the host that all parameters are finite, gamma > 1, R > 0, and both reference values are positive.
    void validate() const {
        mpi::require(std::isfinite(gamma) && gamma > Real{1} && std::isfinite(gas_constant) &&
                     gas_constant > Real{0} && std::isfinite(reference_temperature) &&
                     reference_temperature > Real{0} && std::isfinite(reference_pressure) &&
                     reference_pressure > Real{0},
                     "IdealGas: require finite gamma>1, R>0 and positive reference states");
    }

    /// @brief Returns the specific heat at constant volume.
    /// @return R / (gamma - 1) in Real.
    KOKKOS_INLINE_FUNCTION Real cv() const { return gas_constant / (gamma - Real{1}); }

    /// @brief Returns the specific heat at constant pressure.
    /// @return gamma * cv() in Real.
    KOKKOS_INLINE_FUNCTION Real cp() const { return gamma * cv(); }

    /// @brief Evaluates the full thermodynamic state from pressure and temperature.
    /// @tparam S Scalar type of the inputs and the returned state.
    /// @param p Finite positive absolute pressure.
    /// @param T Finite positive absolute temperature.
    /// @return Full State<S> with all seven properties.
    /// @details Energy uses absolute T (e = cv * T, h = cp * T); only entropy uses the reference state.
    /// Calls Kokkos::abort if p or T is nonpositive or nonfinite.
    template <class S> 
    KOKKOS_INLINE_FUNCTION State<S> from_pT(S p, S T) const {
        if (!(p > S{0}) || !(T > S{0}) || !Kokkos::isfinite(p) || !Kokkos::isfinite(T))
            Kokkos::abort("IdealGas: nonpositive or nonfinite pressure/temperature");

        const auto acoustic = evaluate_acoustic_pT(p, T);
        const S R = static_cast<S>(gas_constant);
        const S c_p = static_cast<S>(cp());

        // Only entropy uses the reference state. The energy relations use absolute T.
        return {.pressure = p,
                .temperature = T,
                .density = acoustic.density,
                .internal_energy = acoustic.internal_energy,
                .enthalpy = c_p * T,
                .entropy = c_p * Kokkos::log(T / static_cast<S>(reference_temperature)) -
                           R * Kokkos::log(p / static_cast<S>(reference_pressure)),
                .sound_speed = acoustic.sound_speed};
    }

    /// @brief Evaluates the acoustic state from pressure and temperature without aborting.
    /// @tparam S Scalar type of the inputs and the acoustic state.
    /// @param p Absolute pressure.
    /// @param T Absolute temperature.
    /// @param state Output state, written only when the call returns true.
    /// @return True if p, T, and all five output fields are finite and positive; false otherwise.
    /// @details Requires a validated gas. Skips enthalpy and entropy (no logarithms).
    template <class S>
    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool try_acoustic_from_pT(S p, S T, AcousticState<S>& state) const {
        if (!positive_finite(p) || !positive_finite(T))
            return false;
        return store_acoustic(evaluate_acoustic_pT(p, T), state);
    }

    /// @brief Recovers the acoustic state from density and specific internal energy without aborting.
    /// @tparam S Scalar type of the inputs and the acoustic state.
    /// @param rho Mass density.
    /// @param e Specific internal energy (with kinetic energy removed).
    /// @param state Output state, written only when the call returns true.
    /// @return True if rho, e, and all five output fields are finite and positive; false otherwise.
    /// @details Requires a validated gas. Stores the supplied rho and e directly.
    template <class S>
    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool try_acoustic_from_rhoe(S rho, S e, AcousticState<S>& state) const {
        if (!positive_finite(rho) || !positive_finite(e))
            return false;
        const S T = e / static_cast<S>(cv());
        const S p = rho * static_cast<S>(gas_constant) * T;
        return store_acoustic({p, T, rho, e, sound_speed(T)}, state);
    }

    /// @brief Recovers the acoustic state from density and pressure without aborting.
    /// @tparam S Scalar type of the inputs and the acoustic state.
    /// @param rho Mass density.
    /// @param p Absolute pressure.
    /// @param state Output state, written only when the call returns true.
    /// @return True if rho, p, and all five output fields are finite and positive; false otherwise.
    /// @details Requires a validated gas. Stores the supplied rho and p directly.
    template <class S>
    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool try_acoustic_from_rhop(S rho, S p, AcousticState<S>& state) const {
        if (!positive_finite(rho) || !positive_finite(p))
            return false;
        const S T = p / (rho * static_cast<S>(gas_constant));
        return store_acoustic({p, T, rho, static_cast<S>(cv()) * T, sound_speed(T)}, state);
    }

    /// @brief Recovers the full state from density and specific internal energy.
    /// @tparam S Scalar type of the inputs and the returned state.
    /// @param rho Finite positive mass density.
    /// @param e Finite positive specific internal energy (with kinetic energy removed).
    /// @return Full State<S>. Density and internal energy are recomputed via from_pT and may differ slightly by rounding.
    /// @details Calls Kokkos::abort if rho or e is nonpositive or nonfinite.
    template <class S> 
    KOKKOS_INLINE_FUNCTION State<S> from_rhoe(S rho, S e) const {
        if (!(rho > S{0}) || !(e > S{0}) || !Kokkos::isfinite(rho) || !Kokkos::isfinite(e))
            Kokkos::abort("IdealGas: nonpositive or nonfinite density/internal energy");

        // Recover T from e = cv*T, then use p = rho*R*T.
        const S T = e / static_cast<S>(cv());
        return from_pT(rho * static_cast<S>(gas_constant) * T, T);
    }

    /// @brief Recovers the full state from pressure and specific entropy.
    /// @tparam S Scalar type of the inputs and the returned state.
    /// @param p Positive absolute pressure.
    /// @param entropy Specific entropy using this model's reference state.
    /// @return Full State<S>.
    /// @details Delegates to from_pT, which aborts if p or the recovered T is nonpositive or nonfinite.
    template <class S>
    KOKKOS_INLINE_FUNCTION State<S> from_ps(S p, S entropy) const {
        // Rearrange the entropy relation to isolate log(T/T_ref).
        const S T = static_cast<S>(reference_temperature) *
                    Kokkos::exp((entropy + static_cast<S>(gas_constant) *
                                               Kokkos::log(p / static_cast<S>(reference_pressure))) /
                                static_cast<S>(cp()));
        return from_pT(p, T);
    }

    /// @brief Recovers the full state from specific static enthalpy and specific entropy.
    /// @tparam S Scalar type of the inputs and the returned state.
    /// @param h Specific static enthalpy (with kinetic energy removed).
    /// @param entropy Specific entropy using this model's reference state.
    /// @return Full State<S>.
    /// @details Delegates to from_pT, which aborts if the recovered p or T is nonpositive or nonfinite.
    template <class S> 
    KOKKOS_INLINE_FUNCTION State<S> from_hs(S h, S entropy) const {
        // Enthalpy fixes T, so the entropy relation gives log(p/p_ref).
        const S T = h / static_cast<S>(cp());
        const S p =
            static_cast<S>(reference_pressure) *
            Kokkos::exp(
                (static_cast<S>(cp()) * Kokkos::log(T / static_cast<S>(reference_temperature)) - entropy) /
                static_cast<S>(gas_constant));
        return from_pT(p, T);
    }

    /// @brief Evaluates the partial derivatives of p = (gamma - 1) * rho * e and T = e / cv.
    /// @tparam S Scalar type of the inputs and the returned derivatives.
    /// @param rho Mass density at the evaluation point.
    /// @param e Specific internal energy at the evaluation point.
    /// @return RhoEDerivatives<S> without checking inputs.
    template <class S> 
    KOKKOS_INLINE_FUNCTION RhoEDerivatives<S> rhoe_derivatives(S rho, S e) const {
        const S gamma_minus_one = static_cast<S>(gamma) - S{1};
        return {gamma_minus_one * e, gamma_minus_one * rho, S{0}, S{1} / static_cast<S>(cv())};
    }

  private:
    /// @brief Returns the adiabatic sound speed sqrt(gamma * R * T).
    /// @tparam S Scalar type of temperature and the returned speed.
    /// @param T Absolute temperature.
    /// @return Sound speed in S.
    template <class S> 
    KOKKOS_INLINE_FUNCTION S sound_speed(S T) const {
        return Kokkos::sqrt(static_cast<S>(gamma) * static_cast<S>(gas_constant) * T);
    }

    /// @brief Evaluates the shared acoustic fields from pressure and temperature.
    /// @tparam S Scalar type of the inputs and returned state.
    /// @param p Absolute pressure.
    /// @param T Absolute temperature.
    /// @return AcousticState<S> without validating the inputs or outputs.
    template <class S> 
    KOKKOS_INLINE_FUNCTION AcousticState<S> evaluate_acoustic_pT(S p, S T) const {
        const S R = static_cast<S>(gas_constant);
        return {p, T, p / (R * T), static_cast<S>(cv()) * T, sound_speed(T)};
    }

    /// @brief Checks that a scalar value is finite and strictly positive.
    /// @tparam S Scalar type to check.
    /// @param value Value to test.
    /// @return True if value > 0 and finite.
    template <class S> KOKKOS_INLINE_FUNCTION static bool positive_finite(S value) {
        return value > S{0} && Kokkos::isfinite(value);
    }

    /// @brief Copies candidate into state only if every field is finite and positive.
    /// @tparam S Scalar type of the acoustic state.
    /// @param candidate Computed acoustic state to check.
    /// @param state Output state, left unchanged on failure.
    /// @return True if candidate was written to state; false otherwise.
    template <class S>
    KOKKOS_INLINE_FUNCTION static bool store_acoustic(AcousticState<S> candidate, AcousticState<S>& state) {
        if (!positive_finite(candidate.pressure) || !positive_finite(candidate.temperature) ||
            !positive_finite(candidate.density) || !positive_finite(candidate.internal_energy) ||
            !positive_finite(candidate.sound_speed))
            return false;
        state = candidate;
        return true;
    }
};

} // namespace krona::thermodynamics