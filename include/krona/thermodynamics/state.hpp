#pragma once

#include <krona/execution/types.hpp>

#include <concepts>

namespace krona::thermodynamics {

/// @brief Full set of local thermodynamic properties for one state.
/// @tparam Scalar Floating-point type used for the properties.
/// @details Uses one consistent unit system throughout. Energies and entropy are per unit mass,
/// without kinetic energy.
template <class Scalar> 
struct State {
    Scalar pressure{};        ///< Static pressure.
    Scalar temperature{};     ///< Absolute temperature.
    Scalar density{};         ///< Mass density (mass per unit volume).
    Scalar internal_energy{}; ///< Specific internal energy e, relative to the model's reference.
    Scalar enthalpy{};        ///< Specific static enthalpy, h = e + p / rho.
    Scalar entropy{};         ///< Specific entropy s, relative to the model's reference state.
    Scalar sound_speed{};     ///< Adiabatic sound speed.
};

/// @brief Thermodynamic properties needed for acoustic fluxes and primitive recovery.
/// @tparam Scalar Floating-point type used for the properties.
/// @details Omits enthalpy and entropy so callers can skip extra work such as entropy logarithms.
template <class Scalar> 
struct AcousticState {
    Scalar pressure{};        ///< Static pressure.
    Scalar temperature{};     ///< Absolute temperature.
    Scalar density{};         ///< Mass density (mass per unit volume).
    Scalar internal_energy{}; ///< Specific internal energy e, relative to the model's reference.
    Scalar sound_speed{};     ///< Adiabatic sound speed.
};

/// @brief Partial derivatives of pressure and temperature in (rho, e) coordinates.
/// @tparam Scalar Floating-point type used for each derivative.
/// @details Here rho is mass density and e is specific internal energy. Used to build
/// Jacobians between primitive and conservative variables.
template <class Scalar> 
struct RhoEDerivatives {
    Scalar dp_drho_e{}; ///< Partial derivative dp/drho at constant e.
    Scalar dp_de_rho{}; ///< Partial derivative dp/de at constant rho.
    Scalar dT_drho_e{}; ///< Partial derivative dT/drho at constant e.
    Scalar dT_de_rho{}; ///< Partial derivative dT/de at constant rho.
};

/// @brief Checks that an equation of state supports (p, T) and (rho, e) conversions to State<Scalar>.
/// @tparam EOS Model type with const from_pT and from_rhoe methods.
/// @tparam Scalar Floating-point type used for both inputs and the returned State<Scalar>.
/// @details Checks only the two signatures and exact return type. It does not require validate(),
/// entropy inversions, try_acoustic_*(), or rhoe_derivatives().
template <class EOS, class Scalar>
concept AcousticEOS = requires(const EOS& eos, Scalar p, Scalar T, Scalar rho, Scalar e) {
    { eos.from_pT(p, T) } -> std::same_as<State<Scalar>>;
    { eos.from_rhoe(rho, e) } -> std::same_as<State<Scalar>>;
};

} // namespace krona::thermodynamics