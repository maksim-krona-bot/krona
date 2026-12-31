#pragma once

#include <krona/boundary/detail/config_binding.hpp>
#include <krona/boundary/physical/configuration.hpp>

#include <optional>

namespace krona::boundary::physical::detail {

/// @brief Converts a constant to the manager's precision. A profile needs a mesh first.
/// @tparam Real Arithmetic type of the manager.
/// @param input Number or CSV path.
/// @return The converted number, or no value for a profile.
template<class Real>
std::optional<Real> constant(const InputParameter& input) {
    const auto* value = std::get_if<std::double_t>(&input);
    if (!value) return std::nullopt;
    return boundary::detail::checked_parameter<Real>(*value, "Physical boundary");
}

/// @brief Converts a vector only when all three components are numbers.
/// @tparam Real Arithmetic type of the manager.
/// @param input Cartesian components.
/// @return A numeric vector, or no value if any component uses a profile.
template<class Real>
std::optional<Vector<Real>> constant(const ConditionVector<InputParameter>& input) {
    const auto x = constant<Real>(input[0]);
    const auto y = constant<Real>(input[1]);
    const auto z = constant<Real>(input[2]);
    if (!x || !y || !z) return std::nullopt;
    return Vector<Real>{*x, *y, *z};
}

/// @brief Constructs a numeric condition only when all parameters are constant.
/// @tparam Condition Condition stored by the manager.
/// @tparam Values Types of its converted parameters.
/// @param values Converted parameters in declaration order.
/// @return No value if any parameter needs a profile.
template<class Condition, class... Values>
std::optional<Condition> make_constant(const std::optional<Values>&... values) {
    if (!(values && ...)) return std::nullopt;
    return Condition{*values...};
}

/// @brief Converts the slip wall velocity when all inputs are constant.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed condition.
template<class Real>
auto condition_cast(const SlipWall<InputParameter>& input) {
    return make_constant<SlipWall<Real>>(constant<Real>(input.velocity));
}

/// @brief Converts the adiabatic wall velocity when all inputs are constant.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed condition.
template<class Real>
auto condition_cast(const AdiabaticWall<InputParameter>& input) {
    return make_constant<AdiabaticWall<Real>>(constant<Real>(input.velocity));
}

/// @brief Converts the wall heat flux and velocity when all inputs are constant.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed condition.
template<class Real>
auto condition_cast(const HeatFluxWall<InputParameter>& input) {
    return make_constant<HeatFluxWall<Real>>(
        constant<Real>(input.flux), constant<Real>(input.velocity));
}

/// @brief Converts the wall temperature and velocity when all inputs are constant.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed condition.
template<class Real>
auto condition_cast(const IsothermalWall<InputParameter>& input) {
    return make_constant<IsothermalWall<Real>>(
        constant<Real>(input.temperature), constant<Real>(input.velocity));
}

/// @brief Converts the inlet velocity and temperature when all inputs are constant.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed condition.
template<class Real>
auto condition_cast(const VelocityInlet<InputParameter>& input) {
    return make_constant<VelocityInlet<Real>>(
        constant<Real>(input.velocity), constant<Real>(input.temperature));
}

/// @brief Converts the reservoir state when all inputs are constant.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed condition.
template<class Real>
auto condition_cast(const TotalConditionsInlet<InputParameter>& input) {
    return make_constant<TotalConditionsInlet<Real>>(
        constant<Real>(input.total_pressure), constant<Real>(input.total_temperature),
        constant<Real>(input.direction), std::optional{input.allow_choking});
}

/// @brief Converts the outlet pressure and the parameters of the selected backflow mode.
/// @tparam Real Arithmetic type of the manager.
/// @param input Parsed outlet.
/// @return No value if the pressure or backflow data needs a profile.
template<class Real>
std::optional<PressureOutlet<Real>> condition_cast(const PressureOutlet<InputParameter>& input) {
    const auto pressure = constant<Real>(input.pressure);
    if (!pressure) return std::nullopt;
    Backflow<Real> back;
    back.mode = input.backflow.mode;
    if (back.mode == BackflowMode::TotalConditions) {
        const auto reservoir = condition_cast<Real>(input.backflow.reservoir);
        if (!reservoir) return std::nullopt;
        back.reservoir = *reservoir;
    } else if (back.mode == BackflowMode::DirectionTemperature) {
        const auto direction = constant<Real>(input.backflow.direction);
        const auto temperature = constant<Real>(input.backflow.temperature);
        if (!direction || !temperature) return std::nullopt;
        back.direction = *direction;
        back.temperature = *temperature;
    }
    return PressureOutlet<Real>{*pressure, back};
}

/// @brief Converts a static state while keeping a prescribed Mach number positive.
/// @tparam Real Arithmetic type of the manager.
/// @tparam Condition Supersonic inlet or far field.
/// @param input Parsed state.
/// @return No value if any component needs a profile.
template<class Real, template<class> class Condition>
    requires (std::is_same_v<Condition<Real>, SupersonicInlet<Real>> || std::is_same_v<Condition<Real>, FarField<Real>>)
auto condition_cast(const Condition<InputParameter>& input) {
    const auto mach = constant<Real>(input.mach);
    if (mach && std::get<std::double_t>(input.mach) != 0)
        mpi::require(*mach > Real{0}, "Physical boundary: prescribed Mach number must be positive");
    return make_constant<Condition<Real>>(
        constant<Real>(input.pressure), constant<Real>(input.temperature),
        constant<Real>(input.velocity), mach, constant<Real>(input.direction));
}

} // namespace krona::boundary::physical::detail
