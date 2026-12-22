#pragma once

#include <cctype>
#include <string>

namespace krona::linalg::detail {

/// @brief Returns an uppercase ASCII copy of a backend option name.
/// @param name Method or preconditioner name (taken by value and modified in place).
/// @return Uppercase version of `name`.
inline std::string upper_name(std::string name) {
    for (auto& c : name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return name;
}

} // namespace krona::linalg::detail
