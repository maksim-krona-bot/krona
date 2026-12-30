#pragma once

namespace krona::transport::properties {

/// @brief Selects the dynamic viscosity correlation.
enum class ViscosityModel { Constant, Sutherland };

/// @brief Selects the thermal conductivity correlation.
enum class ConductivityModel { Constant, ConstantPrandtl };

/// @brief Parameters of the gas's molecular transport correlations.
struct MolecularOptions {
    ViscosityModel viscosity = ViscosityModel::Constant;                 ///< Dynamic viscosity law.
    ConductivityModel conductivity = ConductivityModel::ConstantPrandtl; ///< Thermal conductivity law.
    double dynamic_viscosity = 1.8e-5;                                   ///< Constant dynamic viscosity in Pa s.
    double thermal_conductivity = 0.025;                                 ///< Constant conductivity in W/(m K).
    double prandtl = 0.72;                                               ///< Prandtl number for variable conductivity.
    double reference_viscosity = 1.716e-5;                               ///< Reference viscosity in Pa s.
    double reference_temperature = 273.15;                               ///< Reference temperature in K.
    double sutherland_temperature = 110.4;                               ///< Sutherland temperature in K.
};

} // namespace krona::transport::properties
