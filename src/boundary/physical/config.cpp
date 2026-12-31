#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/decode_conditions.hpp>
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>

namespace krona::boundary::physical {
namespace {

using configuration::Section;
using InputVector = ConditionVector<InputParameter>;

/// @brief Reads one required scalar or profile.
/// @param section Current condition.
/// @param key Name of the parameter.
/// @return Constant or CSV path.
InputParameter scalar(Section& section, std::string_view key) {
    return read_parameter<std::double_t>(section.get(key));
}

/// @brief Reads three independent constants or profiles.
/// @param section Current condition.
/// @param key Vector name.
/// @return Cartesian components in input order.
InputVector vector(Section& section, std::string_view key) {
    return read_parameters<std::double_t, 3>(section.get(key));
}

/// @brief Reads the velocity of a wall that defaults to stationary.
/// @param section Wall settings.
/// @return Wall velocity or three zeros.
InputVector wall_velocity(Section& section) {
    return section.contains("velocity") ? vector(section, "velocity") : InputVector{};
}

/// @brief Reads temperature when the flow model may omit it.
/// @param section Inlet or backflow settings.
/// @return Prescribed temperature or the model's default.
InputParameter temperature(Section& section) {
    return section.contains("temperature") ? scalar(section, "temperature") : InputParameter{};
}

/// @brief Reads the reservoir data shared by inlets and reverse flow.
/// @param section Inlet or backflow settings.
/// @return Pressure, temperature, direction and choking policy.
TotalConditionsInlet<InputParameter> reservoir(Section& section) {
    return {scalar(section, "total_pressure"), scalar(section, "total_temperature"),
            vector(section, "direction"), section.read_or("allow_choking", false)};
}

/// @brief Reads the optional backflow table of a pressure outlet.
/// @param outlet Pressure outlet settings.
/// @return Reverse flow is rejected when the table is absent.
Backflow<InputParameter> backflow(Section& outlet) {
    Backflow<InputParameter> result;
    if (!outlet.contains("backflow")) return result;

    auto section = outlet.section("backflow");
    const auto type = section.get("type");
    const auto name = type.as<std::string>();
    if (name == "TOTAL_CONDITIONS_INLET") {
        result.mode = BackflowMode::TotalConditions;
        result.reservoir = reservoir(section);
    } else if (name == "DIRECTION_TEMPERATURE") {
        result.mode = BackflowMode::DirectionTemperature;
        result.direction = vector(section, "direction");
        result.temperature = temperature(section);
    } else if (name != "REJECT") {
        type.fail("unsupported backflow type '" + name + "'");
    }
    section.require_all_read();
    return result;
}

/// @brief Reads a static state with velocity or a Mach number and direction.
/// @tparam Condition Supersonic inlet or far-field condition.
/// @param section Settings for the prescribed state.
/// @return The state with the unused velocity or Mach fields set to zero.
template<class Condition>
Condition static_flow(Section& section) {
    Condition result;
    result.pressure = scalar(section, "pressure");
    result.temperature = scalar(section, "temperature");
    if (section.contains("velocity")) {
        if (section.contains("mach") || section.contains("direction"))
            section.fail("supply velocity or mach and direction");
        result.velocity = vector(section, "velocity");
    } else {
        const auto mach = section.get("mach");
        result.mach = read_parameter<std::double_t>(mach);
        if (const auto* value = std::get_if<std::double_t>(&result.mach); value && *value <= 0)
            mach.fail("prescribed Mach number must be positive");
        result.direction = vector(section, "direction");
    }
    return result;
}

/// @brief Reads the keys used by this physical condition.
/// @param section Physical settings for one patch.
/// @return The selected condition with each input stored in its own field.
ConfigCondition condition(Section& section) {
    const auto type = section.get("type");
    const auto name = type.as<std::string>();
    if (name == "SYMMETRY") return Symmetry{};
    if (name == "SLIP_WALL") return SlipWall<InputParameter>{wall_velocity(section)};
    if (name == "ADIABATIC_WALL") return AdiabaticWall<InputParameter>{wall_velocity(section)};
    if (name == "ISOTHERMAL_WALL")
        return IsothermalWall<InputParameter>{scalar(section, "temperature"), wall_velocity(section)};
    if (name == "HEAT_FLUX_WALL")
        return HeatFluxWall<InputParameter>{scalar(section, "flux"), wall_velocity(section)};
    if (name == "VELOCITY_INLET")
        return VelocityInlet<InputParameter>{vector(section, "velocity"), temperature(section)};
    if (name == "PRESSURE_OUTLET")
        return PressureOutlet<InputParameter>{scalar(section, "pressure"), backflow(section)};
    if (name == "TOTAL_CONDITIONS_INLET") return reservoir(section);
    if (name == "SUPERSONIC_INLET") return static_flow<SupersonicInlet<InputParameter>>(section);
    if (name == "FAR_FIELD") return static_flow<FarField<InputParameter>>(section);
    if (name == "SUPERSONIC_OUTLET") return SupersonicOutlet{section.read_or("allow_subsonic", false)};
    type.fail("unsupported physical type '" + name + "'");
}

} // namespace

Configuration decode_config(const boundary::Configuration& input) {
    const auto select = [](Section patch) -> std::optional<Section> {
        if (!patch.contains("physical")) return std::nullopt;
        return patch.section("physical");
    };
    const auto decode = [](Section section) {
        auto result = condition(section);
        section.require_all_read();
        return result;
    };
    return decode_conditions<ConfigCondition>(input, select, decode, "missing physical condition table");
}

Configuration parse_config(std::string_view text) {
    return decode_config(boundary::Configuration{configuration::Document::parse(text)});
}

Configuration read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return mpi::guarded([&] {
        return decode_config(boundary::Configuration{configuration::read_file(file, comm)});
    });
}

} // namespace krona::boundary::physical
