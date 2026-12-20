#pragma once

#include <krona/numerics/reconstruction/limiter_types.hpp>
#include <krona/numerics/reconstruction/evaluate.hpp>

#include <utility>

namespace krona::numerics::reconstruction::detail {

// Runtime access to a heterogeneous fields::pack returns a value. Store through
// the typed component instead, so each destination keeps its own scalar type.
/// @brief Returns a writable reference to component C of the limiter output field or pack.
/// @tparam C Zero-based output component index.
/// @tparam Output Writable field view or component pack.
/// @param output Destination factor storage.
/// @param cell Local owned cell index.
/// @return Reference to the factor slot at (cell, C).
template <std::size_t C, class Output>
KOKKOS_INLINE_FUNCTION decltype(auto) factor_destination(const Output& output, std::size_t cell) {
    if constexpr (requires { output.template get<C>(cell); })
        return output.template get<C>(cell);
    else
        return output(cell, C);
}

/// @brief Converts and writes one limiter factor into component C.
/// @tparam C Zero-based output component index.
/// @tparam Output Writable field view or component pack.
/// @tparam R Floating-point type of the computed factor.
/// @param output Destination factor storage.
/// @param cell Local owned cell index.
/// @param factor Computed factor in [0, 1].
template <std::size_t C, class Output, class R>
KOKKOS_INLINE_FUNCTION void store_factor(const Output& output, std::size_t cell, R factor) {
    using Reference = decltype(factor_destination<C>(output, cell));
    using T = std::remove_reference_t<Reference>;
    static_assert(std::is_lvalue_reference_v<Reference> && !std::is_const_v<T> && std::is_floating_point_v<T>,
                  "Reconstruction: factor destinations must be writable floating-point components");
    factor_destination<C>(output, cell) = static_cast<T>(factor);
}

/// @brief Writes one shared limiter factor into every output component in C.
/// @tparam Output Writable field view or component pack.
/// @tparam R Floating-point type of the shared factor.
/// @tparam C Zero-based output component indices.
/// @param output Destination factor storage.
/// @param cell Local owned cell index.
/// @param factor Shared minimum factor in [0, 1].
template <class Output, class R, std::size_t... C>
KOKKOS_INLINE_FUNCTION void store_shared(const Output& output, std::size_t cell, R factor,
                                         std::index_sequence<C...>) {
    (store_factor<C>(output, cell, factor), ...);
}

/// @brief Writes each component's independent limiter factor into output.
/// @tparam Output Writable field view or component pack.
/// @tparam R Floating-point type of the factors.
/// @tparam N Number of reconstructed components.
/// @tparam C Zero-based component indices covering [0, N).
/// @param output Destination factor storage.
/// @param cell Local owned cell index.
/// @param factors Per-component limiter factors in [0, 1].
template <class Output, class R, std::size_t N, std::size_t... C>
KOKKOS_INLINE_FUNCTION void store_factors(const Output& output, std::size_t cell,
                                          const Kokkos::Array<R, N>& factors, std::index_sequence<C...>) {
    (store_factor<C>(output, cell, factors[C]), ...);
}

// Load the same evaluation geometry and formula the flux will use. Keep the component
// loop inside this call, so a face point is assembled only once per base cell.
/// @brief Visitor that evaluates a check point's increments and tightens the cell's running factors.
/// @tparam Real Floating-point type used for bounds and factors.
/// @tparam N Number of reconstructed variables.
/// @tparam Values Cell-value provider.
/// @tparam Limiter Limiter functor taking LimiterContext<Real>.
template <class Real, std::size_t N, class Values, class Limiter>
struct LimitPoint {
    std::size_t cell;                       ///< Owned cell whose limiter factors are updated.
    const Values& values;                   ///< Cell-value provider read by the reconstruction formula.
    const Limiter& limiter;                 ///< Limiter policy mapping bounds and increment to [0, 1].
    const Kokkos::Array<Real, N>& base;     ///< Base cell values for each component.
    const Kokkos::Array<Real, N>& minimum;  ///< Sampled lower bounds for each component.
    const Kokkos::Array<Real, N>& maximum;  ///< Sampled upper bounds for each component.
    Kokkos::Array<Real, N>& factors;        ///< Running minimum limiter factors updated in place.

    /// @brief Evaluates formula at side and lowers factors[c] for every component c.
    /// @tparam Formula Unlimited reconstruction scheme type.
    /// @tparam Side Side descriptor bound to cell.
    /// @param formula Unlimited reconstruction scheme instance.
    /// @param side Side descriptor for the check point.
    template <class Formula, class Side>
    KOKKOS_INLINE_FUNCTION void operator()(const Formula& formula, const Side& side) const {
        KOKKOS_ASSERT(side.cell == cell);
        const auto increments = evaluate_increments<Real>(formula, side, values);
        for (std::size_t c = 0; c < N; ++c) {
            const Real factor = static_cast<Real>(
                limiter(LimiterContext<Real>{cell, c, base[c], minimum[c], maximum[c], increments[c]}));
            KOKKOS_ASSERT(Kokkos::isfinite(factor) && factor >= Real{0} && factor <= Real{1});
            factors[c] = Kokkos::min(factors[c], factor);
        }
    }
};

/// @brief Computes and stores the reconstruction limiter factors for one cell per call.
/// @tparam Real Floating-point type used to compute bounds and factors.
/// @tparam Values Readable values for every base cell and sampled entry.
/// @tparam Stencil Owned rows that supply bounds and the independent list of check points (e.g MeshCellStencil from mesh/cell_stencil.hpp).
/// @tparam Checks Maps each check point to the unlimited formula and side descriptor.
/// @tparam Output Writable field or pack where the factors are stored by cell and component.
/// @tparam Limiter Rule, such as BarthJespersen, that uses the bounds and a proposed correction
/// to choose a factor between zero and one at a test point.
/// @tparam Coupling Componentwise keeps each component's factor. SharedMinimum uses the
/// smallest factor across components and writes it to every output component.
template <class Real, class Values, class Stencil, class Checks, class Output, class Limiter, class Coupling>
struct PrepareFactors {
    Values values;    ///< Cell and sample value provider.
    Stencil stencil;  ///< Per-cell sample and check-point lists.
    Checks checks;    ///< Maps each check point to the unlimited formula and side.
    Output output;    ///< Destination storage for computed limiter factors.
    Limiter limiter;  ///< Limiter policy evaluated at each check point.

    /// @brief Finds the cell's bounds, tests the reconstruction at each point and writes the factors.
    /// @param cell Local index of the owned cell whose factors are being computed.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        constexpr auto N = Values::components;
        // Start the bounds with the cell's own values and allow the full correction initially.
        Kokkos::Array<Real, N> base{}, minimum{}, maximum{}, factors{};
        for (std::size_t c = 0; c < N; ++c) {
            base[c] = minimum[c] = maximum[c] = static_cast<Real>(values(cell, c));
            factors[c] = Real{1};
        }

        // Extend the bounds with the sampled values, such as neighbours and boundary values.
        const auto samples = stencil.sample_count(cell);
        for (std::size_t k = 0; k < samples; ++k) {
            const auto sample = stencil.sample(cell, k);
            for (std::size_t c = 0; c < N; ++c) {
                const Real value = static_cast<Real>(values(sample, c));
                minimum[c] = Kokkos::min(minimum[c], value);
                maximum[c] = Kokkos::max(maximum[c], value);
            }
        }

        // Test the correction at each point and keep the smallest factor for each component.
        const LimitPoint<Real, N, Values, Limiter> limit{cell, values, limiter, base,
                                                         minimum, maximum, factors};
        const auto points = stencil.point_count(cell);
        for (std::size_t k = 0; k < points; ++k)
            checks.visit_point(stencil.point(cell, k), limit);

        // A shared factor uses the most restrictive component in this cell.
        if constexpr (std::is_same_v<Coupling, SharedMinimum>) {
            Real shared = Real{1};
            for (std::size_t c = 0; c < N; ++c)
                shared = Kokkos::min(shared, factors[c]);
            store_shared(output, cell, shared, std::make_index_sequence<Output::components>{});
        } else {
            store_factors(output, cell, factors, std::make_index_sequence<N>{});
        }
    }
};

} // namespace krona::numerics::reconstruction::detail
