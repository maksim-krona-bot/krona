#pragma once

#include <krona/configuration/section.hpp>
#include <krona/mesh/types.hpp>

#include <string>
#include <string_view>

namespace krona::boundary {

/// @brief One labelled patch and all of its input data.
struct PatchConfig {
    mesh::PatchId patch_id;     ///< Zero-based ID in the mesh catalog.
    std::string name;           ///< Name to check against the mesh.
    configuration::Value table; ///< Complete patch table, including any user-defined keys.

    /// @brief Opens a required group of settings with its own record of read keys.
    /// @param key Literal name of a table in this patch.
    /// @return A reader for the selected table.
    [[nodiscard]] configuration::Section section(std::string_view key) const {
        return table.section().section(key);
    }
};

} // namespace krona::boundary
