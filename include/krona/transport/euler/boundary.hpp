#pragma once
#include <krona/boundary/physical/inviscid/evaluate.hpp>
#include <Kokkos_NumericTraits.hpp>

namespace krona::transport::euler {

namespace detail {
// Custom closures can use the prepared face argument.
template<class Closure>
inline constexpr bool uses_prepared_face = true;

/// @brief Maps physical-closure errors to the Euler exterior-state check.
struct ExteriorErrors {
    bool* invalid;
    KOKKOS_INLINE_FUNCTION void fail(boundary::physical::Error, const char*) const { *invalid = true; }
    KOKKOS_INLINE_FUNCTION bool failed() const { return *invalid; }
};

template<class C, class R, class Model, class Law, class Correction>
KOKKOS_INLINE_FUNCTION auto evaluated_exterior(const C& condition, const boundary::FaceContext<R>& context,
                                               flow::Primitive<R, true> inside, const Model& model,
                                               const Law& law, const Correction& correction) {
    bool invalid = false;
    auto exterior = boundary::physical::evaluate_exterior(condition, context, inside, model,
                                                          law, correction, ExteriorErrors{&invalid});
    if (invalid) exterior.pressure = Kokkos::quiet_NaN_v<R>;
    return exterior;
}

} // namespace detail

/// @brief Uses prepared primitive face values for inlets, pressure outlets and far-field conditions.
/// Other conditions use the physical module's inviscid closure with the interior trace.
struct PreparedExterior {
    /// @brief Constructs an exterior state using the face slot when the condition calls for it.
    /// @param face Prepared primitive value stored at context.extended_index.
    /// @tparam R Scalar type used for states and geometry.
    /// @tparam C Typed boundary condition from the patch.
    /// @tparam Model Physical model for this face.
    /// @param context Face geometry and time for sampling profiles.
    /// @param condition Condition assigned to the patch.
    /// @param inside Reconstructed interior trace, or the cell value after fallback.
    /// @param model Supplies the EOS and physical boundary policies.
    template<class R,class C,class Model>
    KOKKOS_INLINE_FUNCTION auto operator()(const boundary::FaceContext<R>& context, const C& condition,
                                           flow::Primitive<R,true> inside,
                                           flow::Primitive<R,true> face, const Model& model) const {
        namespace physical=boundary::physical;
        if constexpr (physical::has_prepared_exterior<C>)
            return face;
        else
            return detail::evaluated_exterior(condition, context, inside, model,
                                              boundary::scalar::NoFluxLaw{}, physical::Corrections<>{});
    }
};

/// @brief Computes the inviscid exterior state from the reconstructed interior trace.
/// @tparam Law Optional law forwarded to custom exterior methods.
/// @tparam Correction Supplies corrections to the boundary evaluation.
template<class Law=boundary::scalar::NoFluxLaw,class Correction=boundary::physical::Corrections<>>
struct EvaluatedExterior {
    Law law{};
    Correction correction{};

    /// @brief Evaluates the boundary condition at the current interior trace.
    /// @param face Placeholder accepted for the closure interface.
    /// @tparam R Scalar type used for states and geometry.
    /// @tparam C Typed boundary condition from the patch.
    /// @tparam Model Physical model for this face.
    /// @param context Face geometry and time for sampling profiles.
    /// @param condition Condition assigned to the patch.
    /// @param inside Reconstructed interior trace, or the cell value after fallback.
    /// @param model Supplies the EOS and physical boundary policies.
    template<class R,class C,class Model>
    KOKKOS_INLINE_FUNCTION auto operator()(const boundary::FaceContext<R>& context, const C& condition,
                                           flow::Primitive<R,true> inside,
                                           [[maybe_unused]] flow::Primitive<R, true> face,
                                           const Model& model) const {
        return detail::evaluated_exterior(condition, context, inside, model, law, correction);
    }
};

namespace detail {

template<class Law, class Correction>
inline constexpr bool uses_prepared_face<EvaluatedExterior<Law, Correction>> = false;

} // namespace detail

template<class L> EvaluatedExterior(L)->EvaluatedExterior<L>;
template<class L,class C> EvaluatedExterior(L,C)->EvaluatedExterior<L,C>;
} // namespace krona::transport::euler