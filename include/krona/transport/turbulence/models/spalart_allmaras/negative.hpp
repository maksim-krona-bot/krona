#pragma once

#include <krona/transport/turbulence/model.hpp>
#include <krona/transport/turbulence/models/spalart_allmaras/source.hpp>

namespace krona::transport::turbulence {

/// @brief The Spalart-Allmaras model that allows negative values of nu_tilde.
/// @tparam Real Floating-point type used for local calculations.
template<class Real = ComputeReal>
struct SpalartAllmarasNegative {
    using real_type = Real;                ///< Precision used by the equation helpers.
    using Flow = FlowState<Real>;          ///< Mean flow at the same point as nu_tilde.
    using Constants = sa::Constants<Real>; ///< Standard SA-neg coefficients.

    static constexpr std::size_t equations = 1;                      ///< SA transports one scalar.
    static constexpr Form form = Form::Kinematic;                    ///< The model returns sources per unit mass.
    static constexpr auto state_error =           ///< Message reported by the host after a failed check.
        "SA-neg needs positive finite wall distance and kinematic viscosity, and finite nu_tilde and gradient";

    /// @brief Working variable and its gradient at one point.
    struct State {
        Real nu_tilde;                     ///< Signed kinematic viscosity transported by SA.
        math::Vector3<Real> grad_nu_tilde; ///< Gradient of the signed variable.

        /// @brief Supplies the gradient for the density term in conservative transport.
        /// @param i Equation index, always zero for SA.
        /// @return Gradient of nu_tilde.
        KOKKOS_INLINE_FUNCTION math::Vector3<Real> gradient([[maybe_unused]] std::size_t i) const {
            KOKKOS_ASSERT(i == 0);
            return grad_nu_tilde;
        }
    };

    /// @brief Checks the cell data needed by SA after the shared flow checks.
    /// @param flow Mean flow and cell distance to the wall.
    /// @param state Working variable and gradient in this cell.
    /// @return True if the model can use these inputs, including negative nu_tilde.
    KOKKOS_INLINE_FUNCTION bool admissible(const Flow& flow, const State& state) const {
        const Real nu = flow.dynamic_viscosity / flow.density;
        return nu > Real{0} && Kokkos::isfinite(nu) &&
               flow.wall_distance > Real{0} && Kokkos::isfinite(flow.wall_distance) &&
               Kokkos::isfinite(state.nu_tilde) && math::isfinite(state.grad_nu_tilde);
    }

    /// @brief Computes the extra dynamic viscosity for momentum and energy.
    /// @param flow Density and molecular viscosity at the evaluation point.
    /// @param state Local SA variable. This call does not need its gradient.
    /// @return Zero for nonpositive nu_tilde, otherwise rho * nu_tilde * fv1.
    KOKKOS_INLINE_FUNCTION Real eddy_viscosity(const Flow& flow, const State& state) const {
        const Real q = state.nu_tilde;
        if (q <= Real{0}) return Real{0};
        const Real nu = flow.dynamic_viscosity / flow.density;
        return flow.density * (q * sa::detail::damping(q, nu).fv1);
    }

    /// @brief Computes the coefficient inside the divergence in the SA equation.
    /// @param flow Density and molecular viscosity at the evaluation point.
    /// @param state Local SA variable.
    /// @return The full kinematic diffusion coefficient, including molecular diffusion.
    KOKKOS_INLINE_FUNCTION Values<SpalartAllmarasNegative> diffusivity(const Flow& flow, const State& state) const {
        const Real nu = flow.dynamic_viscosity / flow.density;
        const Real q = state.nu_tilde;
        const Real fn = q < Real{0} ? sa::detail::negative_diffusion(q, nu).value : Real{1};
        return {(nu + q * fn) / Constants::sigma};
    }

    /// @brief Supplies the derivative used in the conservative density term.
    /// @param flow Density and molecular viscosity at the evaluation point.
    /// @param state Local SA variable.
    /// @return Derivative of the diffusion coefficient with respect to nu_tilde.
    KOKKOS_INLINE_FUNCTION Jacobian<SpalartAllmarasNegative> diffusivity_jacobian(const Flow& flow, 
                                                                                  const State& state) const {
        const Real q = state.nu_tilde;
        if (q >= Real{0}) return {{Real{1} / Constants::sigma}};
        const auto fn = sa::detail::negative_diffusion(q, flow.dynamic_viscosity / flow.density);
        return {{(fn.value + fn.slope) / Constants::sigma}};
    }

    /// @brief Gives each source term separately for checks or output.
    /// @param flow Mean flow and cell distance to the wall.
    /// @param state Working variable and gradient in this cell.
    /// @return The signed terms and the derivative of their sum.
    KOKKOS_INLINE_FUNCTION sa::SourceTerms<Real> source_terms(const Flow& flow, const State& state) const {
        return sa::detail::source_terms(state.nu_tilde, flow.dynamic_viscosity / flow.density,
                                        flow.wall_distance, numerics::viscous::rotation_magnitude(flow.velocity_gradient),
                                        state.grad_nu_tilde.norm2());
    }

    /// @brief Adds production, the wall term and the gradient term.
    /// @param flow Mean flow and cell distance to the wall.
    /// @param state Working variable and gradient in this cell.
    /// @return Source per unit mass.
    KOKKOS_INLINE_FUNCTION Values<SpalartAllmarasNegative> source(const Flow& flow, const State& state) const {
        return {source_terms(flow, state).total()};
    }

    /// @brief Differentiates the source while keeping the flow and gradients fixed.
    /// @param flow Mean flow and cell distance to the wall.
    /// @param state Working variable and gradient used to evaluate the source.
    /// @return Local derivative before the balance operator applies the sign and volume.
    KOKKOS_INLINE_FUNCTION Jacobian<SpalartAllmarasNegative>
    source_jacobian(const Flow& flow, const State& state) const {
        return {{source_terms(flow, state).derivative}};
    }
};

} // namespace krona::transport::turbulence
