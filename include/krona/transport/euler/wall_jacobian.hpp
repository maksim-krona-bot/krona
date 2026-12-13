#pragma once

#include <krona/transport/euler/boundary_jacobian.hpp>

namespace krona::transport::euler {

/// @brief Partial derivatives of the reflected numerical wall pressure.
template<class R>
struct WallPressureDerivative {
    R pressure{};        ///< Derivative with respect to the interior pressure.
    R normal_velocity{}; ///< Derivative with respect to the outward interior normal velocity.
    R temperature{};     ///< Derivative with respect to the interior temperature.
    bool valid = false;  ///< Whether the wall pressure law can linearize this trace.
};

/// @brief Differentiates Rusanov pressure at a stationary reflecting wall for an ideal gas.
struct RusanovWallPressure {
    /// @param trace Interior primitive state (p, u, v, w, T) at the face.
    /// The boundary Jacobian evaluates it at the centroid and uses the owner-cell
    /// state for first order or when the reconstructed state is invalid.
    template<class R, class Parameter, class Domain>
    KOKKOS_INLINE_FUNCTION WallPressureDerivative<R> operator()(flow::Primitive<R, true> trace, 
                                                                numerics::riemann::Vector<R> normal,
                                                                const Thermodynamics<thermodynamics::IdealGas<Parameter>, Domain>& state_law) const {
        const auto state = detail::prepare_state(state_law, trace);
        if (!detail::state_valid(state)) return {};

        const R un = state.velocity.dot(normal);
        const R a = state.sound_speed;
        const R rho = state.density;
        const R twice_positive_un = R{2} * Kokkos::max(un, R{0});
        // The reflected Rusanov pressure is p + rho*un*(a + 2*max(un, 0)).
        // For an ideal gas, rho is proportional to p/T and a is proportional to sqrt(T).
        return {R{1} + rho / trace.pressure * un * (a + twice_positive_un),
                rho * (a + R{2} * twice_positive_un),
                -rho / trace.temperature * un * (R{0.5} * a + twice_positive_un), true};
    }
};

namespace detail {

template<class Closure>
inline constexpr bool uses_wall_reflection = false;

template<>
inline constexpr bool uses_wall_reflection<PreparedExterior> = true;

template<class Law, class Correction>
inline constexpr bool uses_wall_reflection<EvaluatedExterior<Law, Correction>> = true;

/// @brief Applies the owner-state chain rule with the reconstruction increment held fixed.
template<class R, class EOS>
KOKKOS_INLINE_FUNCTION BoundaryJacobian<R> wall_pressure_block(const WallPressureDerivative<R>& slope,
                                                               numerics::riemann::Vector<R> normal, 
                                                               const numerics::riemann::State<R>& owner, const EOS& eos) {
    if (!slope.valid) return {};

    const flow::InternalEnergyState<R> cell{owner.density, owner.velocity, owner.internal_energy};
    const auto primitive = flow::primitive_from_conservative_jacobian(cell, eos);
    BoundaryJacobian<R> result;
    for (std::size_t column = 0; column < 5; ++column) {
        const R du_normal = normal.x * primitive(1, column) + normal.y * primitive(2, column) +
                            normal.z * primitive(3, column);
        const R dp_wall = slope.pressure * primitive(0, column) + slope.normal_velocity * du_normal +
                          slope.temperature * primitive(4, column);
        if (!Kokkos::isfinite(dp_wall)) return {};
        for (std::size_t axis = 0; axis < 3; ++axis)
            result.block(axis + 1, column) = normal[axis] * dp_wall;
    }
    result.valid = true;
    return result;
}

} // namespace detail

/// @brief Uses a pressure derivative for stationary reflecting walls and probes other boundary fluxes.
/// @tparam WallPressure Callable returning the wall pressure derivatives for a trace, normal and state law.
/// An unavailable or invalid derivative selects finite differences of the supplied numerical flux.
template<class WallPressure = RusanovWallPressure>
struct WallLinearization {
    [[no_unique_address]] WallPressure wall_pressure{};

    template<class R, class Condition, class Model, class Closure, class StateLaw, class Solver>
    KOKKOS_INLINE_FUNCTION BoundaryJacobian<R> operator()(const boundary::FaceContext<R>& context,
                                                          const Condition& condition, const Model& model, 
                                                          const Closure& closure,
                                                          const BoundaryLinearizationState<R>& states, 
                                                          const StateLaw& state_law, const Solver& solver) const {
        namespace ph = boundary::physical;
        namespace ri = numerics::riemann;
        using Numeric = ph::condition_type_t<Condition>;
        constexpr bool slip = std::is_same_v<Numeric, ph::SlipWall<R>>;
        const ri::Vector<R> normal{context.nx, context.ny, context.nz};

        if constexpr (detail::uses_wall_reflection<Closure> && (slip || std::is_same_v<Numeric, ph::Symmetry>) &&
                      requires { wall_pressure(states.trace, normal, state_law); }) {
            if constexpr (slip) {
                const auto wall = math::cast<R>(ph::sample_wall_velocity(condition, context));
                const R speed = Kokkos::max(Kokkos::abs(wall.x), Kokkos::max(Kokkos::abs(wall.y), Kokkos::abs(wall.z)));
                
                // Allow cancellation error when projecting a tangential wall velocity.
                const R roundoff = R{8} * Kokkos::epsilon_v<R> * speed;
                if (!ri::detail::finite(wall) || !(Kokkos::abs(wall.dot(normal)) <= roundoff))
                    return FiniteDifferenceBoundary{}(context, condition, model, closure, states, state_law, solver);
            }
            if (ri::detail::unit(normal)) {
                const auto slope = wall_pressure(states.trace, normal, state_law);
                const auto block = detail::wall_pressure_block(slope, normal, states.cell, state_law.eos);
                if (block.valid) return block;
            }
        }
        return FiniteDifferenceBoundary{}(context, condition, model, closure, states, state_law, solver);
    }
};

namespace detail {

template<class WallPressure>
inline constexpr bool linearization_uses_prepared_face<WallLinearization<WallPressure>> = false;

} // namespace detail
} // namespace krona::transport::euler
