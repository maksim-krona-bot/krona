#pragma once

#include <krona/boundary/scalar/face_value.hpp>
#include <krona/boundary/scalar/diagnostic_group.hpp>

namespace krona::boundary::scalar::detail {

/// @brief Evaluates a condition and writes the scalar value in the face's extended field slot.
/// @tparam InvalidRelation Slot for invalid geometry or condition data.
/// @tparam InvalidOutput Slot for an invalid field value.
/// @tparam Real Floating-point type used to compute the face value.
/// @tparam ComponentView Writable rank-one view containing cells followed by boundary face values.
/// @tparam Law Converts prescribed flux density to an outward normal derivative when needed.
/// @tparam Correction Returns the explicit tangential correction for a face.
/// @tparam Flags Device-callable writer with set(Error).
template<auto InvalidRelation, auto InvalidOutput, class Real, class ComponentView, class Law, class Correction, class Flags>
struct FillBoundary {
    ComponentView field;       ///< Scalar values and writable boundary slots.
    Law law;                   ///< Converts prescribed flux to a normal derivative.
    Correction correction;     ///< Computes the tangential increment.
    Flags flags;               ///< Records invalid relations and results.
    std::size_t owned;         ///< Number of local owner cells.

    /// @brief Writes the value for one face after checking it in both arithmetic and storage precision.
    /// @tparam Condition Concrete type assigned to this patch.
    /// @param c Geometry, time and output index of this face.
    /// @param condition Condition copied into the patch kernel.
    /// @details On invalid relation or output, records a flag and skips the write.
    template<class Condition>
    KOKKOS_INLINE_FUNCTION void operator()(const FaceContext<Real>& c, const Condition& condition) const {
        if (c.owner < 0 || static_cast<std::size_t>(c.owner) >= owned ||
            !Kokkos::isfinite(c.distance) || !(c.distance > Real{0})) {
            flags.set(InvalidRelation);
            return;
        }
        fill_face_value<InvalidRelation, InvalidOutput>(c, condition, field, law, correction, flags);
    }
};

/// @brief Gives the caller the two affine relations for assembling or evaluating a boundary term.
/// @tparam Real Floating-point type of the face context and relation.
/// @tparam Sink Device-callable consumer of (context, relation).
/// @tparam Law Converts prescribed flux density to an outward normal derivative when needed.
/// @tparam Correction Returns the explicit tangential correction for a face.
/// @tparam Flags Device-callable writer with set(Error).
template<class Real, class Sink, class Law, class Correction, class Flags>
struct EvaluateBoundary {
    Sink sink;                  ///< Consumes a valid relation at each face.
    Law law;                    ///< Converts prescribed flux to a normal derivative.
    Correction correction;      ///< Computes the tangential increment.
    Flags flags;                ///< Records invalid relations.

    /// @brief Passes this face to the sink when its correction and relation coefficients are finite.
    /// @tparam Condition Concrete type assigned to this patch.
    /// @param c Geometry and time of this face.
    /// @param condition Condition copied into the patch kernel.
    template<class Condition>
    KOKKOS_INLINE_FUNCTION void operator()(const FaceContext<Real>& c, const Condition& condition) const {
        // Even a prescribed face value needs the correction when returning its derivative.
        const Real increment = static_cast<Real>(correction(c));
        const auto relation = make_relation(condition, c, increment, law);
        if (!Kokkos::isfinite(increment) || !finite(relation)) { flags.set(BadRelation); return; }
        sink(c, relation);
    }
};

} // namespace krona::boundary::scalar::detail
