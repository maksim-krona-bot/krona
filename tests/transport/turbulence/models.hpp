#pragma once

#include <krona/transport/turbulence/equations.hpp>

namespace turbulence_tests {

namespace t = krona::transport::turbulence;
namespace v = krona::numerics::viscous;
using R = krona::ComputeReal;
using Flow = t::FlowState<R>;
using Vector = krona::math::Vector3<R>;

/// @brief Manufactured kinematic equation with variable diffusion and a signed unknown.
struct Scalar {
    using real_type = R;
    static constexpr std::size_t equations = 1;
    static constexpr t::Form form = t::Form::Kinematic;
    static constexpr auto state_error = "Scalar: invalid distance, value or gradient";

    /// @brief Named inputs to the scalar closure.
    struct State {
        R q;         ///< Transported scalar.
        Vector grad; ///< Gradient of q.
        KOKKOS_INLINE_FUNCTION Vector gradient(std::size_t) const { return grad; }
    };

    KOKKOS_INLINE_FUNCTION bool admissible(const Flow& f, const State& s) const {
        return f.wall_distance > 0 && Kokkos::isfinite(f.wall_distance) &&
               Kokkos::isfinite(s.q) && krona::math::isfinite(s.grad);
    }
    KOKKOS_INLINE_FUNCTION R eddy_viscosity(const Flow& f, const State& s) const {
        return f.density * Kokkos::max(s.q, R{0});
    }
    KOKKOS_INLINE_FUNCTION t::Values<Scalar> diffusivity(const Flow&, const State& s) const {
        return {1 + s.q*s.q};
    }
    KOKKOS_INLINE_FUNCTION t::Jacobian<Scalar> diffusivity_jacobian(const Flow&, const State& s) const {
        return {{2*s.q}};
    }
    KOKKOS_INLINE_FUNCTION t::Values<Scalar> source(const Flow&, const State& s) const {
        return {3*s.q};
    }
    KOKKOS_INLINE_FUNCTION t::Jacobian<Scalar> source_jacobian(const Flow&, const State&) const {
        return {{3}};
    }
};

/// @brief Adds a linear source using data unavailable to the uncorrected model.
struct Correction {
    R rate; ///< Additional source rate.
    KOKKOS_INLINE_FUNCTION auto source(const Flow&, const Scalar::State& s, t::Values<Scalar> value) const {
        value[0] += rate*s.q;
        return value;
    }
    KOKKOS_INLINE_FUNCTION auto source_jacobian(const Flow&, const Scalar::State&, t::Jacobian<Scalar> j) const {
        j(0, 0) += rate;
        return j;
    }
};

/// @brief Coupled conservative equations with distinct diffusivities and cross derivatives.
struct Pair {
    using real_type = R;
    static constexpr std::size_t equations = 2;
    static constexpr t::Form form = t::Form::Conservative;

    struct State {
        R x, y;        ///< Specific variables.
        Vector dx, dy; ///< Gradients of x and y.
    };

    KOKKOS_INLINE_FUNCTION bool admissible(const Flow&, const State& s) const {
        return s.x >= 0 && s.y > 0 && Kokkos::isfinite(s.x) && Kokkos::isfinite(s.y);
    }
    KOKKOS_INLINE_FUNCTION R eddy_viscosity(const Flow& f, const State& s) const {
        return f.density * s.x / s.y;
    }
    KOKKOS_INLINE_FUNCTION t::Values<Pair> diffusivity(const Flow& f, const State& s) const {
        const R mu = eddy_viscosity(f, s);
        return {f.dynamic_viscosity + mu, f.dynamic_viscosity + 2*mu};
    }
    KOKKOS_INLINE_FUNCTION t::Values<Pair> source(const Flow& f, const State& s) const {
        return {f.density*(s.y - s.x) + s.dx.x, f.density*(2*s.x - s.y) + s.dy.z};
    }
    KOKKOS_INLINE_FUNCTION t::Jacobian<Pair> source_jacobian(const Flow& f, const State&) const {
        return {{-f.density, f.density, 2*f.density, -f.density}};
    }
};

static_assert(t::Model<Scalar> && t::Model<Pair>);
static_assert(!t::Model<Correction>);

} // namespace turbulence_tests
