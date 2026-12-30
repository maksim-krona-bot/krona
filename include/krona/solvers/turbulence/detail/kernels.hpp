#pragma once

#include <krona/transport/balance/providers.hpp>
#include <krona/transport/turbulence/diagnostics.hpp>
#include <krona/transport/turbulence/equations.hpp>
#include <krona/transport/turbulence/models/spalart_allmaras/negative.hpp>

namespace krona::solvers::turbulence::detail {

namespace turb = transport::turbulence;

/// @brief Updates the two coefficients that depend on nu_tilde, including at boundary faces.
/// @tparam Real Arithmetic type for the model.
/// @tparam Viscosity Molecular dynamic viscosity at an extended cell index.
/// @tparam Field Scalar field view.
/// @tparam Output Writable coefficient view.
/// @tparam Flags Device diagnostics for SA.
template<class Real, class Viscosity, class Field, class Output, class Flags>
struct UpdateCoefficients {
    Real density;        ///< Constant mass density.
    Viscosity molecular; ///< Dynamic viscosity without the eddy contribution.
    Field q;             ///< Signed working variable.
    Output eddy;         ///< Extra dynamic viscosity for momentum.
    Output gamma;        ///< Full dynamic diffusion coefficient for SA.
    Flags flags;         ///< Invalid model inputs and outputs.

    /// @brief Evaluates only quantities that do not need wall distance.
    /// @param i Cell, ghost or boundary slot.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Model = turb::SpalartAllmarasNegative<Real>;
        const typename Model::Flow flow{density, static_cast<Real>(molecular(i)), 0, {}};
        const typename Model::State state{static_cast<Real>(q(i)), {}};
        const Real nu = flow.dynamic_viscosity / density;
        if (!(nu > 0) || !Kokkos::isfinite(nu) || !Kokkos::isfinite(state.nu_tilde)) {
            flags.set(turb::Error::State);
            return;
        }
        const turb::Equations equation{Model{}, turb::ConservativeTransport<Real>{}};
        const Real mu_t = equation.model.eddy_viscosity(flow, state);
        const Real d = equation.diffusivity(flow, state)[0];
        bool failed = false;
        const diagnostics::DeviceErrors errors(flags, failed);
        if (!turb::check_coefficient(mu_t, turb::Error::Viscosity, errors) ||
            !turb::check_coefficient(d, turb::Error::Diffusivity, errors)) return;
        eddy(i) = mu_t;
        gamma(i) = d;
    }
};

/// @brief Samples the current gradients when the scalar operator assembles its source.
/// @tparam Real Arithmetic type for SA.
/// @tparam Viscosity Molecular dynamic viscosity at a cell index.
/// @tparam Distance Cell distances to no-slip walls.
/// @tparam VelocityGradient Corrected velocity derivatives in row order.
/// @tparam Field,Gradient Working variable and its three derivatives.
/// @tparam Flags Device diagnostics for SA.
template<class Real, class Viscosity, class Distance, class VelocityGradient, class Field, class Gradient, class Flags>
struct Source {
    Real density;        ///< Constant density used by the conservative fluxes.
    Viscosity molecular; ///< Dynamic molecular viscosity.
    Distance distance;   ///< Positive only at cell centres.
    VelocityGradient du; ///< Gradient after the velocity correction.
    Field q;             ///< Current working variable.
    Gradient dq;         ///< Rebuilt by the scalar solver before sampling.
    Flags flags;         ///< Model diagnostics.

    /// @brief Converts both source terms to volume units in one evaluation.
    /// @param i Owned cell.
    /// @return Source and slope for an increment in nu_tilde.
    KOKKOS_INLINE_FUNCTION transport::balance::LinearizedSource<Real> operator()(std::size_t i) const {
        using Model = turb::SpalartAllmarasNegative<Real>;
        const typename Model::Flow flow{density, static_cast<Real>(molecular(i)), static_cast<Real>(distance(i)),
            {du(i,0), du(i,1), du(i,2), du(i,3), du(i,4), du(i,5), du(i,6), du(i,7), du(i,8)}};
        const typename Model::State state{q(i), {dq.x(i), dq.y(i), dq.z(i)}};
        bool failed = false;
        const diagnostics::DeviceErrors errors(flags, failed);
        if (!turb::check_inputs(Model{}, flow, state, errors)) return {};
        const auto terms = Model{}.source_terms(flow, state);
        return {density * terms.total(), density * terms.derivative};
    }
};

} // namespace krona::solvers::turbulence::detail
