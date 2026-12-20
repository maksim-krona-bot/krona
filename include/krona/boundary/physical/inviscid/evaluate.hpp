#pragma once

#include <krona/boundary/physical/detail/inlet_outlet_evaluation.hpp>
#include <krona/boundary/physical/models.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/physical/relations.hpp>
#include <krona/diagnostics/abort_errors.hpp>

#include <type_traits>

namespace krona::boundary::physical {

namespace detail {

/// @brief Selects walls whose inviscid state depends only on the prescribed wall velocity.
template<class Condition, class Real>
inline constexpr bool is_velocity_wall =
    std::is_same_v<Condition, SlipWall<Real>> ||
    std::is_same_v<Condition, AdiabaticWall<Real>> ||
    std::is_same_v<Condition, IsothermalWall<Real>> ||
    std::is_same_v<Condition, HeatFluxWall<Real>>;

/// @brief Samples the parameters needed by the inviscid closure.
/// @param condition Patch condition, which may carry time-dependent profiles.
/// @param c Face geometry and time supplied to the parameter providers.
/// @return SlipWall<Real> for velocity walls, or the sampled numeric condition otherwise.
template<class Condition, class Real>
KOKKOS_INLINE_FUNCTION auto inviscid_condition(const Condition& condition, const FaceContext<Real>& c) {
    if constexpr (is_velocity_wall<condition_type_t<Condition>, Real>) {
        const auto velocity = sample_wall_velocity(condition, c);
        return SlipWall<Real>{math::cast<Real>(velocity)};
    } else {
        return sample_condition(condition, c);
    }
}

/// @brief Reverses the normal velocity relative to the wall, keeping the other primitive variables.
/// @param inside Interior primitive state at the wall face.
/// @param wall_velocity Prescribed velocity of the wall.
/// @param n Outward unit normal.
/// @return Reflected exterior primitive state.
template<class Real, bool Thermal>
KOKKOS_INLINE_FUNCTION auto reflect(flow::Primitive<Real, Thermal> inside, Vector<Real> wall_velocity,
                                    Vector<Real> n) {
    inside.velocity = inside.velocity - n * (Real{2} * (inside.velocity - wall_velocity).dot(n));
    return inside;
}

template<class Condition> inline constexpr bool has_prepared_exterior = false;
template<class Real> inline constexpr bool has_prepared_exterior<PressureOutlet<Real>> = true;
template<class Real> inline constexpr bool has_prepared_exterior<TotalConditionsInlet<Real>> = true;
template<class Real> inline constexpr bool has_prepared_exterior<SupersonicInlet<Real>> = true;
template<class Real> inline constexpr bool has_prepared_exterior<FarField<Real>> = true;
template<class Real> inline constexpr bool has_prepared_exterior<VelocityInlet<Real>> = true;

} // namespace detail

/// @brief Identifies conditions for which a prepared face sample can supply the exterior state.
/// @tparam Condition Built-in condition or its profiled wrapper.
template<class Condition>
inline constexpr bool has_prepared_exterior = detail::has_prepared_exterior<condition_type_t<Condition>>;

/// @brief Computes the exterior primitive state for an inviscid numerical flux.
/// @tparam Condition Built-in, profiled or custom condition providing a device-callable exterior method.
/// @tparam Real Floating-point type of the face geometry and state.
/// @tparam Model Supplies thermodynamics and any characteristic policy for this face.
/// @tparam Law Optional explicit law for a custom inviscid condition.
/// @tparam Correction Optional correction for an open or custom condition.
/// @tparam Errors Receives failure categories and tracks whether this face failed.
/// @param condition Condition assigned to the patch.
/// @param c Face geometry and time at which to sample providers.
/// @param inside Interior primitive state at the face. The flux operator supplies
/// the reconstructed trace or the owner-cell value for first order or fallback.
/// @param model Flow model for this face.
/// @param law Law forwarded to a custom exterior method.
/// @param correction Corrections used by open or custom conditions.
/// @param errors Error handler. The default aborts from the kernel.
/// @return Exterior state paired with the interior trace. Discard it if the handler reports a failure.
template<class Condition, class Real, class Model, class Law = scalar::NoFluxLaw,
         class Correction = Corrections<>, class Errors = diagnostics::AbortErrors>
KOKKOS_INLINE_FUNCTION auto evaluate_exterior(const Condition& condition, const FaceContext<Real>& c,
                                              flow::Primitive<Real, Model::thermal> inside, const Model& model,
                                              const Law& law = {}, const Correction& correction = {},
                                              const Errors& errors = {}) {
    auto numeric = detail::inviscid_condition(condition, c);
    if (!detail::prepare_parameters(numeric, model, errors, is_profiled<Condition>) ||
        !detail::valid_state(inside, model, errors, Error::Interior))
        return inside;

    const auto exterior = [&] {
        using Numeric = decltype(numeric);
        if constexpr (std::is_same_v<Numeric, SlipWall<Real>>)
            return detail::reflect(inside, numeric.velocity, normal(c));
        else if constexpr (std::is_same_v<Numeric, Symmetry>)
            return detail::reflect(inside, Vector<Real>{}, normal(c));
        else if constexpr (requires { numeric.exterior(c, inside, model, law, correction, errors); })
            return numeric.exterior(c, inside, model, law, correction, errors);
        else
            return detail::evaluate_open(numeric, c, inside, model, correction, errors);
    }();
    if (!errors.failed())
        (void)detail::valid_state(exterior, model, errors, Error::State);
    return exterior;
}

} // namespace krona::boundary::physical
