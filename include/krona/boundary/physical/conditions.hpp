#pragma once

#include <krona/boundary/physical/state.hpp>

#include <array>
#include <type_traits>
#include <variant>

namespace krona::boundary::physical {

/// @brief Numeric conditions use the math vector. Input components can each hold a path.
/// @tparam T Numeric scalar or input parameter.
template<class T>
using ConditionVector = std::conditional_t<std::is_floating_point_v<T>, Vector<T>, std::array<T, 3>>;

/// @brief Sets the normal face velocity to zero and reflects it in the exterior state.
struct Symmetry {};

/// @brief Matches the wall's normal velocity and leaves the tangential flow free to slip.
/// @tparam Real Scalar or input parameter type for the wall velocity.
template<class Real = ComputeReal>
struct SlipWall {
    ConditionVector<Real> velocity{}; ///< Wall velocity in Cartesian coordinates. The default is stationary.
};

/// @brief Prescribes the no-slip velocity and zero outward heat flux at the wall.
/// @tparam Real Scalar or input parameter type for the wall velocity.
template<class Real = ComputeReal>
struct AdiabaticWall {
    ConditionVector<Real> velocity{}; ///< Wall velocity in Cartesian coordinates.
};

/// @brief Prescribes the no-slip velocity and temperature at the wall.
/// @tparam Real Scalar or input parameter type for the wall data.
template<class Real = ComputeReal>
struct IsothermalWall {
    Real temperature{};               ///< Positive absolute temperature of the physical face.
    ConditionVector<Real> velocity{}; ///< Wall velocity in Cartesian coordinates.
};

/// @brief Prescribes the no-slip velocity and outward heat flux per unit area.
/// @tparam Real Scalar or input parameter type for the wall data.
template<class Real = ComputeReal>
struct HeatFluxWall {
    Real flux{};                      ///< Heat-flux density, positive when heat leaves the domain.
    ConditionVector<Real> velocity{}; ///< Wall velocity in Cartesian coordinates.
};

/// @brief Specifies reservoir conditions for a characteristic compressible inlet.
/// @tparam Real Scalar or input parameter type for the inlet data.
template<class Real = ComputeReal>
struct TotalConditionsInlet {
    Real total_pressure{};             ///< Positive stagnation pressure.
    Real total_temperature{};          ///< Positive stagnation temperature.
    ConditionVector<Real> direction{}; ///< Inward flow direction. The manager normalizes it when binding.
    bool allow_choking = false;        ///< Allows the sonic fallback when the subsonic branch has no solution.
};

/// @brief Prescribes the full state entering a supersonic inlet.
/// @tparam Real Scalar or input parameter type for the inlet data.
template<class Real = ComputeReal>
struct SupersonicInlet {
    Real pressure{};                   ///< Positive static pressure.
    Real temperature{};                ///< Positive static temperature.
    ConditionVector<Real> velocity{};  ///< Prescribed Cartesian velocity when mach is zero.
    Real mach{};                       ///< Positive Mach number for deriving speed from the local sound speed.
    ConditionVector<Real> direction{}; ///< Inward flow direction used with a prescribed Mach number.
};

/// @brief Extrapolates the interior state at a compressible outlet.
struct SupersonicOutlet {
    bool allow_subsonic = false;       ///< Also extrapolates at subsonic outflow, including stagnation.
};

/// @brief Ambient state for a compressible characteristic far-field boundary.
/// @tparam Real Scalar or input parameter type for the ambient state data.
template<class Real = ComputeReal>
struct FarField {
    Real pressure{};                   ///< Ambient absolute static pressure.
    Real temperature{};                ///< Ambient static temperature.
    ConditionVector<Real> velocity{};  ///< Ambient Cartesian velocity when mach is zero.
    Real mach{};                       ///< Positive Mach number for deriving the ambient speed.
    ConditionVector<Real> direction{}; ///< Ambient flow direction when Mach is supplied.
};

/// @brief Prescribes velocity for incompressible flow and extrapolates pressure.
/// @tparam Real Scalar or input parameter type for the inlet data.
template<class Real = ComputeReal>
struct VelocityInlet {
    ConditionVector<Real> velocity{}; ///< Prescribed Cartesian velocity.
    Real temperature{};               ///< Prescribed absolute temperature when the model has a thermal equation.
};

/// @brief Selects what to do if flow enters through a pressure outlet.
enum class BackflowMode {
    Reject,              ///< Report reverse flow as an error.
    TotalConditions,     ///< Use a compressible reservoir and characteristic inlet.
    DirectionTemperature ///< Use the given direction and optional temperature for incompressible flow.
};

/// @brief Data for the chosen pressure-outlet backflow treatment.
/// @tparam Real Scalar or input parameter type for the prescribed data.
template<class Real = ComputeReal>
struct Backflow {
    BackflowMode mode = BackflowMode::Reject; ///< Treatment applied when the normal velocity points inward.
    TotalConditionsInlet<Real> reservoir;     ///< Compressible reservoir for TotalConditions.
    ConditionVector<Real> direction{};        ///< Inward direction for DirectionTemperature.
    Real temperature{};                       ///< Temperature for thermal incompressible backflow.
};

/// @brief Prescribes outlet pressure with an explicit policy for reverse flow.
/// @tparam Real Scalar or input parameter type for the outlet data.
template<class Real = ComputeReal>
struct PressureOutlet {
    Real pressure{};         ///< Target static pressure, which may be gauge pressure in incompressible flow.
    Backflow<Real> backflow; ///< Treatment and data used if flow reverses at the outlet.
};

/// @brief True for no-slip wall conditions (`AdiabaticWall`, `IsothermalWall`, `HeatFluxWall`).
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Scalar or input parameter type for the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_no_slip_wall =
    std::is_same_v<Numeric, AdiabaticWall<Real>> ||
    std::is_same_v<Numeric, IsothermalWall<Real>> ||
    std::is_same_v<Numeric, HeatFluxWall<Real>>;

/// @brief True for slip walls and symmetry planes.
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Scalar or input parameter type for the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_slip_or_symmetry =
    std::is_same_v<Numeric, SlipWall<Real>> ||
    std::is_same_v<Numeric, Symmetry>;

namespace detail {

/// @brief Built-in condition types shared by the TOML decoder and the patch manager.
/// @tparam Real Scalar or input parameter type for the numeric parameters.
/// @tparam Additional Alternative types needed by the caller, such as custom conditions or CSV specs.
template<class Real, class... Additional>
using ConditionVariant = std::variant<Symmetry, SlipWall<Real>, AdiabaticWall<Real>,
    IsothermalWall<Real>, HeatFluxWall<Real>, PressureOutlet<Real>, TotalConditionsInlet<Real>,
    VelocityInlet<Real>, SupersonicInlet<Real>, SupersonicOutlet, FarField<Real>, Additional...>;

} // namespace detail

} // namespace krona::boundary::physical