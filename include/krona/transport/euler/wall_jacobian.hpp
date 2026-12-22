#pragma once

#include <krona/transport/euler/boundary_jacobian.hpp>

namespace krona::transport::euler {

/// @brief Partial derivatives of the reflected numerical wall pressure.
/// @tparam R Floating-point type of the derivative entries.
template<class R>
struct WallPressureDerivative {
    R pressure{};        ///< Derivative with respect to the interior pressure.
    R normal_velocity{}; ///< Derivative with respect to the outward interior normal velocity.
    R temperature{};     ///< Derivative with respect to the interior temperature.
    bool valid = false;  ///< Whether the wall pressure law can linearize this trace.
};

/// @brief Differentiates Rusanov pressure at a stationary reflecting wall for an ideal gas.
struct RusanovWallPressure {
    /// @brief Computes partial derivatives of the reflected Rusanov wall pressure.
    /// @tparam R Scalar type used for states and derivatives.
    /// @tparam Parameter Scalar parameter type of `IdealGas`.
    /// @tparam Domain Domain guard type stored in `Thermodynamics`.
    /// @param trace Interior primitive state `(p, u, v, w, T)` at the face.
    /// @param normal Unit outward face normal.
    /// @param state_law Ideal-gas thermodynamics policy used to evaluate state quantities.
    /// @return Partial derivatives with respect to pressure, outward normal velocity, and temperature.
    /// @details The boundary Jacobian evaluates this at the face centroid, using the owner cell state
    /// for first order or after reconstruction fallback.
    template<class R, class Parameter, class Domain>
    KOKKOS_INLINE_FUNCTION WallPressureDerivative<R> operator()(flow::Primitive<R, true> trace, 
                                                                numerics::riemann::Vector<R> normal,
                                                                const Thermodynamics<thermodynamics::IdealGas<Parameter>, Domain>& state_law) const {
        return evaluate(trace, detail::prepare_state(state_law, trace), normal);
    }

    /// @brief Computes partial derivatives reusing an already-prepared interior Riemann state.
    /// @tparam R Scalar type used for states and derivatives.
    /// @param trace Interior primitive state `(p, u, v, w, T)` at the face.
    /// @param state Prepared Riemann state matching `trace`.
    /// @param normal Unit outward face normal.
    /// @return Partial derivatives with respect to pressure, outward normal velocity, and temperature.
    template<class R>
    KOKKOS_INLINE_FUNCTION WallPressureDerivative<R> evaluate(flow::Primitive<R, true> trace,
                                                              const numerics::riemann::State<R>& state,
                                                              numerics::riemann::Vector<R> normal) const {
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

/// @brief True when a boundary closure reflects velocity at stationary slip/symmetry walls.
/// @tparam Closure Exterior-state closure type.
template<class Closure>
inline constexpr bool uses_wall_reflection = false;

/// @brief `PreparedExterior` uses standard wall reflection.
template<>
inline constexpr bool uses_wall_reflection<PreparedExterior> = true;

/// @brief `EvaluatedExterior` uses standard wall reflection.
/// @tparam Law Flux law type stored by `EvaluatedExterior`.
/// @tparam Correction Correction type stored by `EvaluatedExterior`.
template<class Law, class Correction>
inline constexpr bool uses_wall_reflection<EvaluatedExterior<Law, Correction>> = true;

/// @brief Applies the owner-state chain rule with the reconstruction increment held fixed.
/// @tparam R Scalar type used for derivatives.
/// @tparam EOS Equation-of-state type providing derivatives for `dW/dU`.
/// @param slope Wall pressure derivatives with respect to interior primitive variables.
/// @param normal Unit outward face normal.
/// @param owner Owner cell Riemann state used for `dW_cell/dU_cell`.
/// @param eos Equation of state for the chain rule.
/// @return Unit-area Jacobian block acting on owner conservative variables, with validity flag.
template<class R, class EOS>
KOKKOS_INLINE_FUNCTION BoundaryJacobian<R> wall_pressure_block(const WallPressureDerivative<R>& slope,
                                                               numerics::riemann::Vector<R> normal, 
                                                               const numerics::riemann::State<R>& owner, const EOS& eos) {
    if (!slope.valid) return {};

    const auto thermo = eos.rhoe_derivatives(owner.density, owner.internal_energy);
    const auto& velocity = owner.velocity;
    const R inv_density = R{1} / owner.density;
    const R de_drho = (R{0.5} * velocity.norm2() - owner.internal_energy) * inv_density;
    const R dp_dE = thermo.dp_de_rho * inv_density;
    const R dT_dE = thermo.dT_de_rho * inv_density;
    const R dp_drho = thermo.dp_drho_e + thermo.dp_de_rho * de_drho;
    const R dT_drho = thermo.dT_drho_e + thermo.dT_de_rho * de_drho;
    const R dp_wall_dE = slope.pressure * dp_dE + slope.temperature * dT_dE;
    const R un = velocity.dot(normal);

    const Kokkos::Array<R, 5> dp_wall{
        slope.pressure * dp_drho - slope.normal_velocity * un * inv_density + slope.temperature * dT_drho,
        slope.normal_velocity * normal.x * inv_density - dp_wall_dE * velocity.x,
        slope.normal_velocity * normal.y * inv_density - dp_wall_dE * velocity.y,
        slope.normal_velocity * normal.z * inv_density - dp_wall_dE * velocity.z,
        dp_wall_dE};

    BoundaryJacobian<R> result;
    for (std::size_t column = 0; column < 5; ++column) {
        if (!Kokkos::isfinite(dp_wall[column])) return {};
        result.block(1, column) = normal.x * dp_wall[column];
        result.block(2, column) = normal.y * dp_wall[column];
        result.block(3, column) = normal.z * dp_wall[column];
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
    [[no_unique_address]] WallPressure wall_pressure{}; ///< Callable returning wall pressure derivatives.

    /// @brief Linearizes a stationary reflecting wall analytically, falling back to finite differences elsewhere.
    /// @tparam R Scalar type used for states and derivatives.
    /// @tparam Condition Typed boundary condition from the patch manager.
    /// @tparam Model Physical boundary model active on this face.
    /// @tparam Closure Exterior-state closure used by the residual.
    /// @tparam StateLaw Primitive-to-Riemann-state policy.
    /// @tparam Solver Riemann solver used for the finite-difference fallback.
    /// @param context Face geometry and evaluation time.
    /// @param condition Condition assigned to this patch.
    /// @param model Physical boundary model or face-specific data.
    /// @param closure Policy producing the exterior state.
    /// @param states Owner state, interior trace, and optional prepared face value.
    /// @param state_law State preparation policy.
    /// @param solver Numerical flux used when falling back to finite differences.
    /// @return Unit-area boundary Jacobian block and validity flag.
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
                const auto slope = [&] {
                    if constexpr (requires { wall_pressure.evaluate(states.trace, states.trace_state, normal); }) {
                        if (detail::state_valid(states.trace_state))
                            return wall_pressure.evaluate(states.trace, states.trace_state, normal);
                    }
                    return wall_pressure(states.trace, normal, state_law);
                }();
                const auto block = detail::wall_pressure_block(slope, normal, states.cell, state_law.eos);
                if (block.valid) return block;
            }
        }
        return FiniteDifferenceBoundary{}(context, condition, model, closure, states, state_law, solver);
    }
};

namespace detail {

/// @brief `WallLinearization` reads the prepared face slot only through the closure policy when falling back.
/// @tparam WallPressure Wall pressure derivative policy type.
template<class WallPressure>
inline constexpr bool linearization_uses_prepared_face<WallLinearization<WallPressure>> = false;

} // namespace detail
} // namespace krona::transport::euler
