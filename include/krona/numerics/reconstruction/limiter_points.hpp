#pragma once

#include <krona/numerics/reconstruction/limited.hpp>

namespace krona::numerics::reconstruction {

/// @brief Selects one trace evaluation to check when limiting its base cell.
/// @tparam Point Face-point descriptor type (defaults to FacePoint<>).
template <class Point = FacePoint<>>
struct FaceCheckPoint {
    Point point;                      ///< Face point where the trace is evaluated.
    bool boundary = false;            ///< True for a physical boundary face.
    FaceSide side = FaceSide::Owner;  ///< Ignored for boundary faces.
};

/// @brief Checks the formulas and points used for the actual face evaluations.
/// @tparam Traces FaceTraces with the unlimited schemes bound to their side providers.
template <class Traces>
struct FaceChecks {
    Traces traces; ///< Unlimited FaceTraces evaluated at each check point.

    /// @brief Visits the formula and side descriptor for one face check point.
    /// @tparam Point Face-point descriptor type.
    /// @tparam Visitor Device callable accepting (formula, side).
    /// @param check Face check point identifying inner/boundary and side.
    /// @param visit Callback invoked with the matching formula and side descriptor.
    template <class Point, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_point(const FaceCheckPoint<Point>& check, const Visitor& visit) const {
        if (check.boundary)
            traces.visit_boundary(check.point, visit);
        else
            traces.visit_inner(check.point, check.side, visit);
    }

    /// @brief Validates that traces are unlimited and cover cells below owned_end.
    /// @tparam Exec Kokkos execution space used for limiter preparation.
    /// @tparam Values Cell-value field or pack.
    /// @param values Cell-value provider whose extent is checked.
    /// @param owned_end Exclusive upper bound on owned base cells.
    template <class Exec, class Values>
    void validate(const Values& values, std::size_t owned_end) const {
        static_assert(!detail::is_limited<decltype(traces.inner.formula)> &&
                      !detail::is_limited<decltype(traces.boundary.formula)>,
                      "Prepare factors from the unlimited schemes");
        traces.template validate_owned<Exec>(values, owned_end);
    }
};

/// @brief Evaluates the face limiter at every quadrature point of each incident face.
/// @tparam Traces Unlimited FaceTraces bound to their side providers.
/// @tparam Rule Face quadrature rule supplying point_count(face) and point(face, slot).
template<class Traces, class Rule>
struct QuadratureFaceChecks {
    Traces traces;   ///< Unlimited FaceTraces evaluated at each quadrature point.
    Rule quadrature; ///< Face quadrature rule providing sample offsets.

    /// @brief Visits the formula and side descriptor for every quadrature point on check's face.
    /// @tparam Point Face-point descriptor type.
    /// @tparam Visitor Device callable accepting (formula, side).
    /// @param check Face check point identifying the face, boundary flag and side.
    /// @param visit Callback invoked once per quadrature slot on the face.
    template<class Point, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_point(const FaceCheckPoint<Point>& check, const Visitor& visit) const {
        const auto face = check.point.face;
        const auto count = quadrature.point_count(face);
        const FaceChecks checks{traces};
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto q = quadrature.point(face, slot);
            checks.visit_point(FaceCheckPoint{FacePoint<>{face, q.offset, slot}, check.boundary, check.side}, visit);
        }
    }

    /// @brief Validates quadrature accessibility, unlimited traces and value extents.
    /// @tparam Exec Kokkos execution space used for limiter preparation.
    /// @tparam Values Cell-value field or pack.
    /// @param values Cell-value provider whose extent is checked.
    /// @param owned_end Exclusive upper bound on owned base cells.
    template<class Exec, class Values>
    void validate(const Values& values, std::size_t owned_end) const {
        detail::require_accessible<Exec, Rule>();
        FaceChecks{traces}.template validate<Exec>(values, owned_end);
    }
};

/// @brief Checks one formula at arbitrary prepared cell-relative points.
/// @tparam Formula Unlimited formula accepting the point descriptors returned by the cell stencil.
template <class Formula>
struct PointChecks {
    Formula formula;                ///< Unlimited reconstruction formula to test.
    std::size_t value_entries = 0;  ///< Length covering all additional samples used by the point descriptors.

    /// @brief Visits the bound formula and the supplied side descriptor.
    /// @tparam Side Point descriptor type returned by the cell stencil.
    /// @tparam Visitor Device callable accepting (formula, side).
    /// @param side Point descriptor to inspect.
    /// @param visit Callback invoked with (formula, side).
    template <class Side, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_point(const Side& side, const Visitor& visit) const {
        visit(formula, side);
    }

    /// @brief Validates that formula is unlimited and its inputs cover owned_end and value_entries.
    /// @tparam Exec Kokkos execution space used for limiter preparation.
    /// @tparam Values Cell-value field or pack.
    /// @param values Cell-value provider whose extent is checked.
    /// @param owned_end Exclusive upper bound on owned base cells.
    template <class Exec, class Values>
    void validate(const Values& values, std::size_t owned_end) const {
        static_assert(!detail::is_limited<Formula>, "Prepare factors from the unlimited scheme");
        detail::validate_values<Exec>(values, Kokkos::max(owned_end, value_entries));
        detail::validate_formula<Exec, Values::components>(formula, {owned_end, value_entries});
    }
};

} // namespace krona::numerics::reconstruction
