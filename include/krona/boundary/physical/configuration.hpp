#pragma once

#include <krona/boundary/parameter.hpp>
#include <krona/boundary/patch_conditions.hpp>
#include <krona/boundary/physical/conditions.hpp>

#include <cmath>

namespace krona::boundary::physical {

/// @brief Keeps the input precision until the manager selects its arithmetic type.
using InputParameter = boundary::Parameter<std::double_t>;

/// @brief The same condition types used by the manager, with a number or CSV path per component.
using ConfigCondition = detail::ConditionVariant<InputParameter>;

/// @brief Physical conditions for one mesh.
using Configuration = boundary::PatchConditions<ConfigCondition>;

} // namespace krona::boundary::physical
