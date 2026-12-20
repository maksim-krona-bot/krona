#pragma once

#include <krona/boundary/physical/detail/evaluation.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/diagnostics/abort_errors.hpp>

namespace krona::boundary::physical {

/// @brief Computes the physical face value in the caller's kernel.
/// @tparam Condition Built-in, profiled or custom condition providing a device-callable face method.
/// @tparam Real Floating-point type of the face geometry and state.
/// @tparam Model Supplies thermodynamics or material data and any characteristic policy.
/// @tparam Law Supplies heat-flux conversion when the condition needs it.
/// @tparam Correction Supplies the explicit tangential increments of the primitive variables.
/// @tparam Errors Receives failure categories and lets the caller detect whether this face failed.
/// @param condition Condition assigned to the current patch.
/// @param c Face geometry and time at which to sample providers.
/// @param inside Interior state to which the condition is applied, optionally reconstructed.
/// @param model Flow model for this face.
/// @param law Flux-to-gradient conversion for thermal wall conditions.
/// @param correction Explicit corrections used by the numeric closure.
/// @param errors Error handler. The default aborts from the kernel. Manager launches pass a batch handler.
/// @return Physical primitive value for the face sample. Discard it if the handler reports a failure.
/// @details Pass unit directions for numeric conditions evaluated directly. Profiled directions are
/// normalized after sampling. EOS and material routines keep their own domain and error contracts.
template<class Condition, class Real, class Model, class Law = scalar::NoFluxLaw,
         class Correction = Corrections<>, class Errors = diagnostics::AbortErrors>
KOKKOS_INLINE_FUNCTION auto evaluate_face(const Condition& condition, const FaceContext<Real>& c,
                                          flow::Primitive<Real, Model::thermal> inside, const Model& model,
                                          const Law& law = {}, const Correction& correction = {},
                                          const Errors& errors = {}) {
    auto numeric = sample_condition(condition, c);
    if (!detail::prepare_parameters(numeric, model, errors, is_profiled<Condition>) ||
        !detail::valid_state(inside, model, errors, Error::Interior))
        return inside;

    if constexpr (std::is_same_v<decltype(numeric), HeatFluxWall<Real>> && !scalar::FluxLaw<Law, Real>) {
        errors.fail(Error::Unsupported, "Physical boundary: heat-flux wall requires an explicit flux law");
        return inside;
    } else {
        const auto face = detail::evaluate_numeric(numeric, c, inside, model, law, correction, errors);
        if (!errors.failed())
            (void)detail::valid_state(face, model, errors, Error::State);
        return face;
    }
}

} // namespace krona::boundary::physical