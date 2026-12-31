#pragma once

#include <krona/boundary/configuration.hpp>
#include <krona/boundary/patch_conditions.hpp>

#include <string>
#include <string_view>
#include <utility>

namespace krona::boundary {

/// @brief Reads one model's conditions from the shared patch list.
/// @tparam Condition Type stored for a patch.
/// @tparam Select Returns an optional settings table for the requested field or model.
/// @tparam Decode Builds a condition from the selected table.
/// @param input Patch names, IDs and settings read once for all models.
/// @param select Selects a table without reading unrelated model settings.
/// @param decode Checks the chosen table and returns its typed condition.
/// @param missing Message for a labelled patch without the selected settings.
/// @return Conditions in file order. The manager checks unlabelled coverage against the mesh.
template<class Condition, class Select, class Decode>
[[nodiscard]] PatchConditions<Condition> decode_conditions(const Configuration& input, Select select,
                                                           Decode decode, std::string_view missing) {
    PatchConditions<Condition> result;
    result.patches.reserve(input.patches().size());
    for (const auto& patch : input.patches()) {
        auto section = select(patch.table.section());
        if (!section)
            patch.table.fail(std::string{missing} + " on patch '" + patch.name + "'");
        result.patches.push_back({patch.patch_id, patch.name, decode(std::move(*section))});
    }
    if (auto patch = input.unlabelled()) {
        if (auto section = select(std::move(*patch)))
            result.unlabelled = decode(std::move(*section));
    }
    return result;
}

} // namespace krona::boundary
