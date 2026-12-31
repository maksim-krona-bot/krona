#pragma once

#include <krona/boundary/parameter.hpp>
#include <krona/boundary/patch_conditions.hpp>

#include <cmath>
#include <string>

namespace krona::boundary::scalar {

/// @brief How the scalar equation uses its prescribed parameter.
enum class Kind { FixedValue, NormalGradient, FixedFlux };

/// @brief One value, normal gradient or outward flux on a patch.
struct ConditionConfig {
    Kind kind = Kind::FixedValue;                   ///< Meaning of the parameter.
    boundary::Parameter<std::double_t> parameter{}; ///< Constant or CSV path.
};

/// @brief All patch conditions for a named scalar.
struct Configuration : boundary::PatchConditions<ConditionConfig> {
    std::string field; ///< Literal field name under the scalar table.
};

} // namespace krona::boundary::scalar
