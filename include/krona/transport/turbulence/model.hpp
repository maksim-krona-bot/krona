#pragma once

#include <krona/math/static_matrix.hpp>
#include <krona/numerics/viscous/kinematics.hpp>

#include <concepts>

namespace krona::transport::turbulence {

/// @brief Local mean-flow data in physical units, independent of the flow solver.
/// @tparam Real Floating-point type used for local arithmetic.
template<class Real = ComputeReal>
struct FlowState {
    Real density;                                                ///< Mass per unit volume.
    Real dynamic_viscosity;                                      ///< Molecular dynamic viscosity.
    Real wall_distance;                                          ///< Distance from the cell centre to the nearest wall.
    numerics::viscous::VelocityGradient<Real> velocity_gradient; ///< Rows are grad(u), grad(v), grad(w).
};

/// @brief Units and differential form of the model's native transport equations.
enum class Form {
    Kinematic,   ///< Material derivative with kinematic diffusion and sources per mass.
    Conservative ///< Transport of rho*q with dynamic diffusion and sources per volume.
};

/// @brief Local coefficients or sources in the model's equation order.
/// @tparam M Model defining its arithmetic type and number of equations.
template<class M>
using Values = Kokkos::Array<typename M::real_type, M::equations>;

/// @brief Local derivatives in equation rows and specific-variable columns.
/// @tparam M Model defining its arithmetic type and number of equations.
template<class M>
using Jacobian = math::StaticMatrix<typename M::real_type, M::equations>;

/// @brief Contract for one or more scalar equations with diagonal isotropic diffusion.
/// @tparam M Device-copyable closure with its own named local State and constants.
template<class M>
concept Model = requires(const M& model, const FlowState<typename M::real_type>& flow,
                         const typename M::State& state) {
    requires (M::equations > 0);
    requires (M::form == Form::Kinematic || M::form == Form::Conservative);
    { model.admissible(flow, state) } -> std::same_as<bool>;
    { model.eddy_viscosity(flow, state) } -> std::same_as<typename M::real_type>;
    { model.diffusivity(flow, state) } -> std::same_as<Values<M>>;
    { model.source(flow, state) } -> std::same_as<Values<M>>;
    { model.source_jacobian(flow, state) } -> std::same_as<Jacobian<M>>;
};

} // namespace krona::transport::turbulence
