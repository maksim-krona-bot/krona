#pragma once

#include <krona/boundary/physical/configuration.hpp>
#include <krona/boundary/scalar/configuration.hpp>
#include <krona/configuration/error.hpp>

namespace krona::boundary {

/// @brief Checks that the flow and an extra scalar do not set the same field.
/// @details Call once per active scalar before binding both managers on the same mesh.
/// @tparam Model Physical model used by the flow manager.
/// @param flow Physical conditions for this calculation.
/// @param scalar Conditions for one active scalar.
template<class Model>
void validate_combination(const physical::Configuration& flow, const scalar::Configuration& scalar) {
    if constexpr (Model::thermal) {
        const bool labelled = !flow.patches.empty() && !scalar.patches.empty();
        const bool unlabelled = flow.unlabelled && scalar.unlabelled;
        if (scalar.field == "temperature" && (labelled || unlabelled))
            throw configuration::Error({}, 0, 0, {},
                                       "scalar.temperature conflicts with the physical temperature field");
    }
}

} // namespace krona::boundary
