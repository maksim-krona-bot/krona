#pragma once

#include <krona/mesh/types.hpp>

#include <optional>
#include <string>
#include <vector>

namespace krona::boundary {

/// @brief Conditions for one field or model, ready to match against a mesh.
/// @tparam Condition Data needed to assign one patch.
template<class Condition>
struct PatchConditions {
    /// @brief A labelled condition in input order.
    struct Entry {
        mesh::PatchId patch_id; ///< Mesh patch ID.
        std::string name;       ///< Exact mesh name.
        Condition condition;    ///< Parameters owned by this model.
    };

    std::vector<Entry> patches;           ///< All labelled patches, including locally empty ones.
    std::optional<Condition> unlabelled;  ///< One condition for all faces without a label.
};

} // namespace krona::boundary
