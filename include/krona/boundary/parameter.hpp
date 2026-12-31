#pragma once

#include <krona/configuration/value.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <string>
#include <variant>

namespace krona::boundary {

/// @brief A constant or a CSV path. Reading a parameter never opens the file.
/// @tparam Real Floating-point type of a constant.
template<std::floating_point Real>
using Parameter = std::variant<Real, std::filesystem::path>;

/// @brief Reads one number or profile path from any patch setting.
/// @tparam Real Floating-point type of a constant.
/// @param value Scalar setting or one component of an array.
/// @return The constant or the path as written in the input.
template<std::floating_point Real>
[[nodiscard]] Parameter<Real> read_parameter(const configuration::Value& value) {
    const auto kind = value.kind();
    if (kind == configuration::Kind::String) {
        const auto path = value.as<std::string>();
        if (path.empty() || path.find('\0') != std::string::npos)
            value.fail("expected a nonempty CSV path without embedded NULs");
        return std::filesystem::path{path};
    }
    if (kind != configuration::Kind::Integer && kind != configuration::Kind::FloatingPoint)
        value.fail("expected a number or a CSV path");
    return value.as<Real>();
}

/// @brief Reads a fixed number of components. Each can use its own profile.
/// @tparam Real Floating-point type of each constant.
/// @tparam N Required component count.
/// @param value Array of numbers and CSV paths.
/// @return Parameters in input order.
template<std::floating_point Real, std::size_t N>
[[nodiscard]] std::array<Parameter<Real>, N> read_parameters(const configuration::Value& value) {
    if (value.size() != N) value.fail("expected an array of length " + std::to_string(N));
    std::array<Parameter<Real>, N> result;
    for (std::size_t i = 0; i < N; ++i) result[i] = read_parameter<Real>(value.at(i));
    return result;
}

} // namespace krona::boundary
