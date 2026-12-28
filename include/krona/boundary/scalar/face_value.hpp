#pragma once

#include <krona/boundary/scalar/conditions.hpp>

#include <cstddef>

namespace krona::boundary::scalar {

/// @brief Evaluates and stores one scalar boundary value for an already validated face context.
/// @tparam BadRelation Diagnostic slot for an invalid increment or affine relation.
/// @tparam BadOutput Diagnostic slot for an invalid owner, face value or storage conversion.
/// @tparam Real Arithmetic type of the face context.
/// @tparam Condition Scalar condition or profile assigned to the patch.
/// @tparam View Writable rank-one field containing local cells and boundary slots.
/// @tparam Law Converts prescribed flux density to a normal derivative when required.
/// @tparam Correction Device provider of the tangential increment.
/// @tparam Flags Device writer accepting the two diagnostic slots.
/// @param c Context with valid geometry, owner and extended index.
/// @param condition Condition to sample at this face.
/// @param field Borrowed field whose boundary slot is updated on success.
/// @param law Optional normal flux law.
/// @param correction Correction used for non-Dirichlet relations.
/// @param flags Diagnostics of the calling operator.
template<auto BadRelation, auto BadOutput, class Real, class Condition, class View,
         class Law, class Correction, class Flags>
KOKKOS_INLINE_FUNCTION void fill_face_value(const FaceContext<Real>& c, const Condition& condition,
                                            const View& field, const Law& law,
                                            const Correction& correction, Flags flags) {
    using Value = typename View::non_const_value_type;
    Real next;
    if constexpr (is_fixed_value<Condition>) {
        next = static_cast<Real>(profile::sample(condition.value, c));
    } else {
        const Real increment = static_cast<Real>(correction(c));
        const auto relation = make_relation(condition, c, increment, law);
        if (!Kokkos::isfinite(increment) || !finite(relation)) {
            flags.set(BadRelation);
            return;
        }
        // A zero owner coefficient must not read an uninitialized cell.
        const Real owner = relation.value_owner == Real{0}
            ? Real{0} : static_cast<Real>(field(static_cast<std::size_t>(c.owner)));
        if (!Kokkos::isfinite(owner)) {
            flags.set(BadOutput);
            return;
        }
        next = relation.face_value(owner);
    }
    const Value stored = static_cast<Value>(next);
    if (!Kokkos::isfinite(next) || !Kokkos::isfinite(stored)) {
        flags.set(BadOutput);
        return;
    }
    field(c.extended_index) = stored;
}

} // namespace krona::boundary::scalar
