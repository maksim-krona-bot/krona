#pragma once

#include <krona/transport/turbulence/model.hpp>

namespace krona::transport::turbulence {

/// @brief Retains the model's native equation form.
struct NativeTransport {};

/// @brief Requests transport of rho*q using continuity.
/// @tparam Real Arithmetic type of the local density gradient.
template<class Real = ComputeReal>
struct ConservativeTransport {
    math::Vector3<Real> density_gradient; ///< Physical gradient at the evaluation point, zero for uniform density.
};

/// @brief Leaves the native source and its derivative unchanged.
struct NoCompressibilityCorrection {};

/// @brief Combines a closure, transport form and optional native source correction at one point.
/// @tparam M Physical model with local scalar equations.
/// @tparam Transport NativeTransport or ConservativeTransport in the model precision.
/// @tparam Correction Optional policy providing source and source_jacobian transformations.
/// @details For kinematic models the conservative source includes the product rule term
/// -D_i grad(rho).grad(q_i). Linearization holds flow and reconstructed gradients fixed.
template<Model M, class Transport = NativeTransport, class Correction = NoCompressibilityCorrection>
struct Equations {
    using Real = typename M::real_type; ///< Local arithmetic precision.
    using State = typename M::State;    ///< Named variables and their gradients.
    using Flow = FlowState<Real>;       ///< Mean-flow inputs at the same point.

    static_assert(std::same_as<Transport, NativeTransport> || std::same_as<Transport, ConservativeTransport<Real>>);
    static constexpr bool convert = M::form == Form::Kinematic &&
                                    std::same_as<Transport, ConservativeTransport<Real>>; ///< Needs density weighting.
    static constexpr Form form = convert ? Form::Conservative : M::form;                  ///< Units of the returned coefficients.

    M model;                                       ///< Closure and constants.
    [[no_unique_address]] Transport transport{};   ///< Local formulation data.
    [[no_unique_address]] Correction correction{}; ///< Optional local source correction and its extra inputs.

    /// @brief Returns the coefficient multiplying each gradient inside the divergence.
    /// @param flow,state Local mean flow and model state.
    KOKKOS_INLINE_FUNCTION Values<M> diffusivity(const Flow& flow, const State& state) const {
        auto d = model.diffusivity(flow, state);
        if constexpr (convert)
            for (std::size_t i = 0; i < M::equations; ++i) d[i] *= flow.density;
        return d;
    }

    /// @brief Returns source densities before volume integration.
    /// @param flow,state Local mean flow and model state.
    KOKKOS_INLINE_FUNCTION Values<M> source(const Flow& flow, const State& state) const {
        auto s = model.source(flow, state);
        if constexpr (!std::same_as<Correction, NoCompressibilityCorrection>)
            s = correction.source(flow, state, s);
        if constexpr (convert) {
            const auto d = model.diffusivity(flow, state);
            for (std::size_t i = 0; i < M::equations; ++i)
                s[i] = flow.density * s[i] - d[i] * projection(state, i);
        }
        return s;
    }

    /// @brief Returns dS/dq before the balance operator applies the minus sign and volume.
    /// @param flow,state Local mean flow and model state used for the residual.
    KOKKOS_INLINE_FUNCTION Jacobian<M> source_jacobian(const Flow& flow, const State& state) const {
        auto j = model.source_jacobian(flow, state);
        if constexpr (!std::same_as<Correction, NoCompressibilityCorrection>)
            j = correction.source_jacobian(flow, state, j);
        if constexpr (convert) {
            const auto dd = model.diffusivity_jacobian(flow, state);
            for (std::size_t i = 0; i < M::equations; ++i) {
                const Real p = projection(state, i);
                for (std::size_t k = 0; k < M::equations; ++k)
                    j(i, k) = flow.density * j(i, k) - dd(i, k) * p;
            }
        }
        return j;
    }

private:
    /// @brief Contracts the density gradient with the transported scalar gradient.
    /// @param state Local turbulence variables and gradients.
    /// @param i Equation index in model order.
    KOKKOS_INLINE_FUNCTION Real projection(const State& state, std::size_t i) const {
        return math::dot(transport.density_gradient, state.gradient(i));
    }
};

} // namespace krona::transport::turbulence
