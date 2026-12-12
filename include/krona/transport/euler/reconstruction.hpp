#pragma once

#include <krona/numerics/reconstruction/face_traces.hpp>
#include <krona/numerics/reconstruction/schemes/polynomial.hpp>
#include <krona/transport/detail/component_pack.hpp>

namespace krona::transport::euler {

/// @brief Adapts face traces of p, u, v, w and T to the Euler flux operator.
/// @tparam Traces Bound formulas and side providers for inner and boundary faces.
/// @tparam Values Primitive samples read by the trace formulas.
template <class Traces, class Values>
struct Reconstruction {
    Traces traces;
    Values primitives;
    using inner_formula = decltype(Traces::inner.formula);
    using boundary_formula = decltype(Traces::boundary.formula);

    /// @brief Returns the primitive pack shared by both formulas.
    [[nodiscard]] KOKKOS_INLINE_FUNCTION const auto& values() const {
        return primitives;
    }

    /// @brief Evaluates both traces at the centroid of an inner face.
    /// @tparam Real Scalar used to evaluate the formulas.
    /// @param f Local face index in the inner range.
    template <class Real>
    KOKKOS_INLINE_FUNCTION auto interior(std::size_t f) const {
        return interior<Real>(numerics::reconstruction::FacePoint<>{f});
    }

    /// @brief Evaluates both traces at a supplied point on an inner face.
    template <class Real>
    KOKKOS_INLINE_FUNCTION auto interior(const numerics::reconstruction::FacePoint<>& point) const {
        return traces.template inner_values<Real>(primitives, point);
    }

    /// @brief Evaluates the owner's trace at an exterior boundary face centroid.
    /// @tparam Real Scalar used to evaluate the formula.
    /// @param f Local face index in the boundary range.
    template <class Real>
    KOKKOS_INLINE_FUNCTION auto boundary(std::size_t f) const {
        return boundary<Real>(numerics::reconstruction::FacePoint<>{f});
    }

    /// @brief Evaluates the owner's trace at a supplied point on a physical boundary face.
    template <class Real>
    KOKKOS_INLINE_FUNCTION auto boundary(const numerics::reconstruction::FacePoint<>& point) const {
        return traces.template boundary_values<Real>(primitives, point);
    }

    /// @brief Checks the primitive field and the sampled inputs of the requested formulas.
    /// @tparam Exec Execution space that will read the reconstruction inputs.
    /// @param cells Number of packed cell primitives, including MPI ghosts.
    /// @param extended Minimum extent for a boundary launch. Includes face slots if the closure needs them.
    /// @param with_boundary Whether to check the boundary formula inputs as well.
    template <class Exec>
    void validate(std::size_t cells, std::size_t extended, bool with_boundary) const {
        transport::detail::validate_pack<Exec, 5, false>(values(), with_boundary ? extended : cells);
        traces.template validate_inner<Exec>(primitives);
        if (with_boundary)
            traces.template validate_boundary<Exec>(primitives);
    }

    /// @brief Visits the fields read by the requested trace formulas.
    template <class Visitor>
    void visit_inputs(const Visitor& visit, bool with_boundary) const {
        traces.visit_inputs(visit, with_boundary);
    }
};

} // namespace krona::transport::euler
