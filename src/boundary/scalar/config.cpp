#include <krona/boundary/scalar/config.hpp>
#include <krona/boundary/decode_conditions.hpp>
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>

namespace krona::boundary::scalar {
namespace {

/// @brief Reads only the selected field's table.
/// @param section Settings for one scalar on one patch.
/// @return The type and its constant or profile.
ConditionConfig read_condition(configuration::Section section) {
    const auto type = section.get("type");
    const auto name = type.as<std::string>();
    ConditionConfig result;
    if (name == "FIXED_VALUE")
        result = {Kind::FixedValue, read_parameter<std::double_t>(section.get("value"))};
    else if (name == "NORMAL_GRADIENT")
        result = {Kind::NormalGradient, read_parameter<std::double_t>(section.get("gradient"))};
    else if (name == "FIXED_FLUX")
        result = {Kind::FixedFlux, read_parameter<std::double_t>(section.get("flux"))};
    else if (name == "ZERO_GRADIENT")
        result = {Kind::NormalGradient, std::double_t{0}};
    else
        type.fail("unsupported scalar type '" + name + "'");
    section.require_all_read();
    return result;
}

} // namespace

Configuration decode_config(const boundary::Configuration& input, std::string_view field) {
    if (field.empty()) throw configuration::Error({}, 0, 0, {}, "scalar field name must not be empty");
    const auto select = [field](configuration::Section patch) -> std::optional<configuration::Section> {
        const auto scalars = patch.find("scalar");
        if (!scalars) return std::nullopt;
        const auto selected = scalars->section().find(field);
        if (!selected) return std::nullopt;
        return selected->section();
    };
    const auto missing = "missing scalar condition table for '" + std::string{field} + "'";
    return {decode_conditions<ConditionConfig>(input, select, read_condition, missing), std::string{field}};
}

Configuration parse_config(std::string_view text, std::string_view field) {
    return decode_config(boundary::Configuration{configuration::Document::parse(text)}, field);
}

Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm) {
    return mpi::guarded([&] {
        return decode_config(boundary::Configuration{configuration::read_file(file, comm)}, field);
    });
}

} // namespace krona::boundary::scalar
