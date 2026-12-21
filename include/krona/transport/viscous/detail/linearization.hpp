#pragma once

#include <krona/flow/state_jacobian.hpp>
#include <krona/thermodynamics/state.hpp>
#include <krona/transport/viscous/detail/face_data.hpp>

namespace krona::transport::viscous::detail {

/// @brief Maps an increment of velocity normal derivative to an increment of traction.
/// @tparam R Scalar type used for viscosity and geometry.
/// @param face Prepared face data providing normal, viscosity, bulk viscosity, and slip flag.
/// @param du_dn Perturbation of the outward normal derivative of velocity.
/// @return Resulting traction perturbation vector (projected onto the normal for slip/symmetry walls).
template<class R>
KOKKOS_INLINE_FUNCTION Vector<R> traction_increment(const FaceData<R>& face, Vector<R> du_dn) {
    const auto n = face.normal;
    const R mu = face.material.molecular.dynamic_viscosity;
    const R normal_slope = face.material.bulk + mu / R{3};
    return wall_traction(du_dn * (mu * n.norm2()) + n * (normal_slope * du_dn.dot(n)), n, face.free_slip);
}

/// @brief Writes one primitive derivative column of the outward flux density.
/// @tparam R Scalar type of the matrix entries.
/// @param block 5x5 Jacobian matrix in primitive variables to update.
/// @param column Column index being written (`1..3` for velocity components, `4` for temperature).
/// @param face Prepared face data providing the face velocity for viscous work.
/// @param traction Base traction vector on the face.
/// @param d_traction Derivative of traction with respect to `column`.
/// @param d_velocity Derivative of face velocity with respect to `column`.
/// @param d_heat Derivative of outward heat flux with respect to `column`.
template<class R>
KOKKOS_INLINE_FUNCTION void flux_column(math::Matrix5<R>& block, std::size_t column, const FaceData<R>& face,
                                        Vector<R> traction, Vector<R> d_traction, Vector<R> d_velocity, R d_heat) {
    block(1, column) = -d_traction.x;
    block(2, column) = -d_traction.y;
    block(3, column) = -d_traction.z;
    block(4, column) = d_heat - face.velocity.dot(d_traction) - d_velocity.dot(traction);
}

/// @brief Returns the Cartesian unit basis vector for axis `index` (`0 = x, 1 = y, 2 = z`).
/// @tparam R Scalar type of the vector components.
/// @param index Axis index in `{0, 1, 2}`.
/// @return Unit basis vector along `index`.
template<class R>
KOKKOS_INLINE_FUNCTION Vector<R> axis(std::size_t index) {
    return {R(index == 0), R(index == 1), R(index == 2)};
}

/// @brief Differentiates one side of the two-point term, with explicit gradients and coefficients fixed.
/// @tparam R Scalar type of the matrix entries.
/// @param face Prepared face data providing normal, velocity, and frozen material coefficients.
/// @param traction Base traction vector on the face.
/// @param normal_slope Derivative of the normal jump term with respect to this cell's value (`+-1 / h`).
/// @param value_weight Interpolation weight of this cell in the face velocity.
/// @return 5x5 Jacobian block with respect to this cell's primitive variables.
template<class R>
KOKKOS_INLINE_FUNCTION math::Matrix5<R> inner_primitive_block(const FaceData<R>& face, Vector<R> traction,
                                                              R normal_slope, R value_weight) {
    math::Matrix5<R> block;
    for (std::size_t k = 0; k < 3; ++k) {
        const auto e = axis<R>(k);
        flux_column(block, k + 1, face, traction, traction_increment(face, e * normal_slope),
                    e * value_weight, R{0});
    }
    block(4, 4) = -face.material.molecular.thermal_conductivity * normal_slope * face.normal.norm2();
    return block;
}

/// @brief Converts a primitive-variable Jacobian block to conservative variables via `dW/dU`.
/// @tparam R Scalar type of the matrix entries and state.
/// @tparam EOS Equation-of-state type providing `from_pT` (or `try_acoustic_from_pT`) and `rhoe_derivatives`.
/// @param primitive 5x5 Jacobian block with respect to `(p, u, v, w, T)`.
/// @param state Cell primitive state where `dW/dU` is evaluated.
/// @param eos Equation of state used for thermodynamic state and derivatives.
/// @param block Output 5x5 Jacobian block with respect to conservative densities.
/// @return True when thermodynamics succeeded and all entries of `block` are finite.
template<class R, class EOS>
KOKKOS_INLINE_FUNCTION bool conservative_block(const math::Matrix5<R>& primitive, State<R> state,
                                                const EOS& eos, math::Matrix5<R>& block) {
    const auto thermo = [&] {
        if constexpr (requires(thermodynamics::AcousticState<R>& q) {
            eos.try_acoustic_from_pT(state.pressure, state.temperature, q);
        }) {
            thermodynamics::AcousticState<R> q;
            if (!eos.try_acoustic_from_pT(state.pressure, state.temperature, q))
                return thermodynamics::AcousticState<R>{};
            return q;
        } else {
            const auto q = eos.from_pT(state.pressure, state.temperature);
            return thermodynamics::AcousticState<R>{q.pressure, q.temperature, q.density, q.internal_energy, q.sound_speed};
        }
    }();
    if (!positive(thermo.density) || !Kokkos::isfinite(thermo.internal_energy)) return false;
    const auto jacobian = flow::primitive_from_conservative_jacobian(
        flow::InternalEnergyState<R>{thermo.density, state.velocity, thermo.internal_energy}, eos);
    block = primitive * jacobian;
    for (const auto x : block.values)
        if (!Kokkos::isfinite(x)) return false;
    return true;
}

} // namespace krona::transport::viscous::detail
