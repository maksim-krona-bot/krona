#pragma once

#include <krona/execution/types.hpp>
#include <krona/mpi/error.hpp>

#include <cmath>

namespace krona::thermodynamics {

/// @brief Incompressible material with fixed density.
/// @tparam Real Floating-point type used to store the density parameter.
/// @details Set rho, then call validate() on the host before using the model in kernels.
template <class Real = ComputeReal> 
struct ConstantDensity {
    Real rho = 1000; ///< Constant mass density (mass per unit volume).

    /// @brief Checks on the host that rho is finite and positive.
    void validate() const {
        mpi::require(std::isfinite(rho) && rho > Real{0},
                     "ConstantDensity: density must be finite and positive");
    }

    /// @brief Returns the constant density.
    /// @tparam S Scalar type of the ignored temperature argument and the returned density.
    /// @return Constant density cast to S.
    /// @details Accepts a temperature argument only to match the thermal material interface;
    /// it performs no input check.
    template <class S> KOKKOS_INLINE_FUNCTION S density(S) const { return static_cast<S>(rho); }
};

/// @brief Incompressible material with fixed density and constant specific heat.
/// @tparam Real Floating-point type used to store the material parameters.
/// @details Set the parameters, then call validate() on the host before using the model in kernels.
template <class Real = ComputeReal> 
struct ThermalConstantDensity {
    Real rho = 1000;                  ///< Constant mass density (mass per unit volume).
    Real specific_heat = 4200;        ///< Specific heat (energy per unit mass per unit temperature).
    Real reference_temperature = 273; ///< Temperature where specific internal energy is zero.

    /// @brief Checks on the host that density, specific heat, and reference temperature are finite and positive.
    void validate() const {
        ConstantDensity<Real>{rho}.validate();
        mpi::require(std::isfinite(specific_heat) && specific_heat > Real{0} &&
                     std::isfinite(reference_temperature) && reference_temperature > Real{0},
                     "ThermalConstantDensity: require positive heat capacity and reference temperature");
    }

    /// @brief Returns the constant density.
    /// @tparam S Scalar type of the ignored temperature argument and the returned density.
    /// @return Constant density cast to S.
    /// @details Accepts a temperature argument only to match the material interface;
    /// it performs no input check.
    template <class S> 
    KOKKOS_INLINE_FUNCTION S density(S) const { return static_cast<S>(rho); }

    /// @brief Returns specific internal energy relative to reference_temperature.
    /// @tparam S Scalar type used for temperature and energy.
    /// @param T Temperature of the state.
    /// @return specific_heat * (T - reference_temperature). Negative values are valid when T < reference_temperature.
    template <class S> 
    KOKKOS_INLINE_FUNCTION S internal_energy(S T) const {
        return static_cast<S>(specific_heat) * (T - static_cast<S>(reference_temperature));
    }

    /// @brief Returns specific static enthalpy as internal_energy(T) + p / rho.
    /// @tparam S Scalar type of the inputs and the returned enthalpy.
    /// @param p Static pressure used for the p / rho term.
    /// @param T Temperature used to evaluate internal energy.
    /// @return Specific static enthalpy e + p / rho.
    template <class S> 
    KOKKOS_INLINE_FUNCTION S enthalpy(S p, S T) const {
        return internal_energy(T) + p / static_cast<S>(rho);
    }
};

} // namespace krona::thermodynamics