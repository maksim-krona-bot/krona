#pragma once

#include <krona/numerics/reconstruction/face_traces.hpp>

namespace krona::numerics::reconstruction {

/// @brief Scales a scheme's complete increment by a prepared cellwise factor.
/// @tparam Formula Unlimited scheme that was checked when preparing the factors.
/// @tparam Factors Readable field with one shared factor or one factor per variable.
/// @details A factor of zero gives the constant trace. If all factors are zero the wrapped scheme is skipped.
template <class Formula, class Factors>
struct Limited {
    Formula formula; ///< Unlimited reconstruction scheme wrapped by this adapter.
    Factors factors; ///< Borrowed cellwise limiter factors in [0, 1].

    /// @brief Reports both the wrapped formula's inputs and the limiter factor field to a host visitor.
    /// @tparam Visitor Host callable accepting (name, provider, extent[, InputComponents]).
    /// @param visit Callback receiving each borrowed input.
    /// @param extent Required base-cell and sample extents.
    template <class Visitor>
    void visit_inputs(const Visitor& visit, StencilExtents extent) const {
        detail::visit_formula_inputs(formula, extent, visit);
        visit("factor", factors, extent.base_cells, InputComponents::SharedOrPerVariable);
    }

    /// @brief Evaluates one component's limited increment, skipping formula when the factor is zero.
    /// @tparam Real Arithmetic type of the returned increment.
    /// @tparam Side Side descriptor exposing cell.
    /// @tparam Values Cell-value provider.
    /// @param side Side descriptor for the trace.
    /// @param values Cell-value provider.
    /// @param component Zero-based variable index.
    /// @return Scaled reconstruction increment.
    template <class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION Real increment(const Side& side, const Values& values, std::size_t component) const {
        static_assert(Factors::components == 1 || Factors::components == Values::components);
        const Real factor = cell_factor<Real>(side.cell, component);
        if (factor == Real{0})
            return Real{0};
        return factor * evaluate_increment<Real>(formula, side, values, component);
    }

    /// @brief Evaluates limited increments for all components, preserving coupled evaluation when provided.
    /// @tparam Real Arithmetic type of the returned increments.
    /// @tparam Side Side descriptor exposing cell.
    /// @tparam Values Cell-value provider.
    /// @param side Side descriptor for the trace.
    /// @param values Cell-value provider.
    /// @return Array of scaled reconstruction increments.
    template <class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION auto increments(const Side& side, const Values& values) const {
        static_assert(Factors::components == 1 || Factors::components == Values::components);
        if constexpr (requires { formula.template increments<Real>(side, values); }) {
            return coupled_increments<Real>(side, values);
        } else {
            return detail::scalar_increments<Real>(*this, side, values,
                                                   std::make_index_sequence<Values::components>{});
        }
    }

private:
    /// @brief Evaluates a coupled formula once and scales each nonzero component by its cell factor.
    /// @tparam Real Arithmetic type of the returned increments.
    /// @tparam Side Side descriptor exposing cell.
    /// @tparam Values Cell-value provider.
    /// @param side Side descriptor for the trace.
    /// @param values Cell-value provider.
    /// @return Array of scaled increments (all zero if every factor is zero).
    template <class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION auto coupled_increments(const Side& side, const Values& values) const {
        Kokkos::Array<Real, Values::components> scales{};
        bool nonzero = false;
        for (std::size_t c = 0; c < Values::components; ++c) {
            scales[c] = cell_factor<Real>(side.cell, c);
            nonzero |= scales[c] != Real{0};
        }
        if (!nonzero)
            return scales;

        const auto deltas = evaluate_increments<Real>(formula, side, values);
        for (std::size_t c = 0; c < Values::components; ++c) {
            if (scales[c] != Real{0})
                scales[c] *= deltas[c];
        }
        return scales;
    }

    /// @brief Reads the limiter factor for one cell and component (or slot 0 for a shared factor).
    /// @tparam Real Arithmetic type of the returned factor.
    /// @param cell Local cell index.
    /// @param component Zero-based variable index.
    /// @return Factor value asserted to lie in [0, 1].
    template <class Real>
    KOKKOS_INLINE_FUNCTION Real cell_factor(std::size_t cell, std::size_t component) const {
        const Real factor = static_cast<Real>(factors(cell, Factors::components == 1 ? 0 : component));
        KOKKOS_ASSERT(factor >= Real{0} && factor <= Real{1});
        return factor;
    }
};

/// @brief Applies prepared factors to both trace formulas while keeping their respective side providers.
/// @tparam Inner Inner trace binding type.
/// @tparam Boundary Boundary trace binding type.
/// @tparam Data Shared stencil context type.
/// @tparam Factors Limiter factor field or pack.
/// @param traces Unlimited FaceTraces to wrap.
/// @param factors Borrowed cellwise limiter factors.
/// @return FaceTraces wrapping both formulas in Limited.
template <class Inner, class Boundary, class Data, class Factors>
auto limited(const FaceTraces<Inner, Boundary, Data>& traces, Factors factors) {
    return FaceTraces{Trace{traces.inner.sides, Limited{traces.inner.formula, factors}},
                      Trace{traces.boundary.sides, Limited{traces.boundary.formula, factors}}, traces.data};
}

namespace detail {

/// @brief Trait reporting whether Formula is a Limited wrapper (false by default).
/// @tparam Formula Candidate formula type.
template <class Formula>
inline constexpr bool is_limited = false;

/// @brief Specialization recognizing Limited<Formula, Factors>.
/// @tparam Formula Wrapped unlimited formula type.
/// @tparam Factors Factor field or pack type.
template <class Formula, class Factors>
inline constexpr bool is_limited<Limited<Formula, Factors>> = true;

} // namespace detail

} // namespace krona::numerics::reconstruction
