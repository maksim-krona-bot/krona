#pragma once

#include <krona/boundary/gradient.hpp>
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

/// @brief Applies the prescribed normal derivative independently of trace rounding.
/// @tparam WriteValue Also store the physical trace from the same relation.
/// @tparam Field Scalar component, writable when WriteValue is true.
/// @tparam Gradient Writable Cartesian gradient field.
/// @tparam Flags Device diagnostics.
template<bool WriteValue, class Field, class Gradient, class Flags>
struct FillGradient {
    Field field;        ///< Extended scalar.
    Gradient gradient;  ///< Extended Cartesian derivatives.
    Flags flags;        ///< Errors in the current batch.

    /// @brief Preserves the tangential part of the owner gradient.
    /// @tparam Real Arithmetic type.
    /// @param c Face geometry and owner index.
    /// @param relation Evaluated scalar law with the tangential correction.
    template<class Real>
    KOKKOS_INLINE_FUNCTION void operator()(const FaceContext<Real>& c, const Relation<Real>& relation) const {
        const auto o = static_cast<std::size_t>(c.owner);
        const Real value = static_cast<Real>(field(o));
        const math::Vector3<Real> g{static_cast<Real>(gradient(o, 0)), static_cast<Real>(gradient(o, 1)),
                                    static_cast<Real>(gradient(o, 2))};
        const auto result = math::cast<typename Gradient::value_type>(
            face_gradient(g, {c.nx, c.ny, c.nz}, relation.normal_gradient(value)));
        if (!Kokkos::isfinite(value) || !math::isfinite(result)) {
            flags.set(BadOutput);
            return;
        }
        if constexpr (WriteValue) {
            const auto next = static_cast<typename Field::non_const_value_type>(relation.face_value(value));
            if (!Kokkos::isfinite(next)) {
                flags.set(BadOutput);
                return;
            }
            field(c.extended_index) = next;
        }
        gradient(c.extended_index, 0) = result.x;
        gradient(c.extended_index, 1) = result.y;
        gradient(c.extended_index, 2) = result.z;
    }
};

} // namespace krona::boundary::scalar::detail
