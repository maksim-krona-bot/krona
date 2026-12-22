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
    const auto n = face.normal;
    const R n2 = n.norm2();
    const R mu = face.material.molecular.dynamic_viscosity;
    const R iso = mu * n2 * normal_slope;
    const R aniso = (face.material.bulk + mu / R{3}) * normal_slope;
    const R traction_vals[3]{traction.x, traction.y, traction.z};
    const R normal_vals[3]{n.x, n.y, n.z};
    for (std::size_t k = 0; k < 3; ++k) {
        const R scale = aniso * normal_vals[k];
        Vector<R> d_traction{n.x * scale, n.y * scale, n.z * scale};
        if (k == 0) d_traction.x += iso;
        else if (k == 1) d_traction.y += iso;
        else d_traction.z += iso;
        block(1, k + 1) = -d_traction.x;
        block(2, k + 1) = -d_traction.y;
        block(3, k + 1) = -d_traction.z;
        block(4, k + 1) = -face.velocity.dot(d_traction) - value_weight * traction_vals[k];
    }
    block(4, 4) = -face.material.molecular.thermal_conductivity * normal_slope * n2;
    return block;
}

/// @brief Builds the two primitive Jacobian blocks of an inner face in one pass.
/// @tparam R Scalar type of the matrix entries.
/// @param face Prepared face data providing normal, velocity, and frozen material coefficients.
/// @param traction Base traction vector on the face.
/// @param own_slope Derivative of the normal jump term with respect to the row cell (`+-1 / h`).
/// @param own_weight Interpolation weight of the row cell in the face velocity.
/// @param own Output 5x5 Jacobian block with respect to the row cell's primitives.
/// @param off Output 5x5 Jacobian block with respect to the neighbour cell's primitives.
/// @details Uses the exact antisymmetry of the two-point normal derivative between owner and neighbour.
template<class R>
KOKKOS_INLINE_FUNCTION void inner_primitive_blocks(const FaceData<R>& face, Vector<R> traction,
                                                   R own_slope, R own_weight,
                                                   math::Matrix5<R>& own, math::Matrix5<R>& off) {
    own = {};
    off = {};
    const auto n = face.normal;
    const R n2 = n.norm2();
    const R mu = face.material.molecular.dynamic_viscosity;
    const R iso = mu * n2 * own_slope;
    const R aniso = (face.material.bulk + mu / R{3}) * own_slope;
    const R off_weight = R{1} - own_weight;
    const R traction_vals[3]{traction.x, traction.y, traction.z};
    const R normal_vals[3]{n.x, n.y, n.z};
    for (std::size_t k = 0; k < 3; ++k) {
        const R scale = aniso * normal_vals[k];
        Vector<R> d_traction{n.x * scale, n.y * scale, n.z * scale};
        if (k == 0) d_traction.x += iso;
        else if (k == 1) d_traction.y += iso;
        else d_traction.z += iso;
        const R u_dot_dt = face.velocity.dot(d_traction);
        own(1, k + 1) = -d_traction.x;
        own(2, k + 1) = -d_traction.y;
        own(3, k + 1) = -d_traction.z;
        own(4, k + 1) = -u_dot_dt - own_weight * traction_vals[k];
        off(1, k + 1) = d_traction.x;
        off(2, k + 1) = d_traction.y;
        off(3, k + 1) = d_traction.z;
        off(4, k + 1) = u_dot_dt - off_weight * traction_vals[k];
    }
    const R heat_diag = -face.material.molecular.thermal_conductivity * own_slope * n2;
    own(4, 4) = heat_diag;
    off(4, 4) = -heat_diag;
}

/// @brief Evaluates the primitive-from-conservative Jacobian `dW/dU` at a primitive cell state.
/// @tparam R Scalar type of the state and matrix entries.
/// @tparam EOS Equation-of-state type providing `from_pT` (or `try_acoustic_from_pT`) and `rhoe_derivatives`.
/// @param state Cell primitive state where `dW/dU` is evaluated.
/// @param eos Equation of state used for thermodynamic state and derivatives.
/// @param jacobian Output 5x5 Jacobian `dW/dU`.
/// @return True when thermodynamics succeeded with positive density and finite internal energy.
template<class R, class EOS>
KOKKOS_INLINE_FUNCTION bool primitive_to_conservative_matrix(State<R> state, const EOS& eos,
                                                             math::Matrix5<R>& jacobian) {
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
    jacobian = flow::primitive_from_conservative_jacobian(
        flow::InternalEnergyState<R>{thermo.density, state.velocity, thermo.internal_energy}, eos);
    return true;
}

/// @brief Multiplies an inner viscous primitive block (or sum of such blocks) by `dW/dU`.
/// @tparam P Scalar type of the primitive viscous block.
/// @tparam R Scalar type of `dW/dU`.
/// @tparam Out Scalar type of the resulting conservative Jacobian block.
/// @param primitive Block whose row 0, column 0, and entries `(1..3, 4)` are identically zero.
/// @param jacobian `dW/dU` whose rows `1..3` are nonzero only in columns `0` and `row`.
/// @param block Output 5x5 conservative Jacobian block.
/// @return True when every entry of `block` is finite.
template<class P, class R, class Out>
KOKKOS_INLINE_FUNCTION bool inner_conservative_block(const math::Matrix5<P>& primitive,
                                                     const math::Matrix5<R>& jacobian,
                                                     math::Matrix5<Out>& block) {
    block = {};
    const Out j10 = static_cast<Out>(jacobian(1, 0));
    const Out j20 = static_cast<Out>(jacobian(2, 0));
    const Out j30 = static_cast<Out>(jacobian(3, 0));
    const Out j11 = static_cast<Out>(jacobian(1, 1));
    const Out j22 = static_cast<Out>(jacobian(2, 2));
    const Out j33 = static_cast<Out>(jacobian(3, 3));
    const Out j40 = static_cast<Out>(jacobian(4, 0));
    const Out j41 = static_cast<Out>(jacobian(4, 1));
    const Out j42 = static_cast<Out>(jacobian(4, 2));
    const Out j43 = static_cast<Out>(jacobian(4, 3));
    const Out j44 = static_cast<Out>(jacobian(4, 4));

    for (std::size_t row = 1; row < 4; ++row) {
        const Out p1 = static_cast<Out>(primitive(row, 1));
        const Out p2 = static_cast<Out>(primitive(row, 2));
        const Out p3 = static_cast<Out>(primitive(row, 3));
        const Out b0 = p1 * j10 + p2 * j20 + p3 * j30;
        const Out b1 = p1 * j11;
        const Out b2 = p2 * j22;
        const Out b3 = p3 * j33;
        if (!Kokkos::isfinite(b0) || !Kokkos::isfinite(b1) || !Kokkos::isfinite(b2) || !Kokkos::isfinite(b3))
            return false;
        block(row, 0) = b0;
        block(row, 1) = b1;
        block(row, 2) = b2;
        block(row, 3) = b3;
    }

    const Out p41 = static_cast<Out>(primitive(4, 1));
    const Out p42 = static_cast<Out>(primitive(4, 2));
    const Out p43 = static_cast<Out>(primitive(4, 3));
    const Out p44 = static_cast<Out>(primitive(4, 4));
    const Out b40 = p41 * j10 + p42 * j20 + p43 * j30 + p44 * j40;
    const Out b41 = p41 * j11 + p44 * j41;
    const Out b42 = p42 * j22 + p44 * j42;
    const Out b43 = p43 * j33 + p44 * j43;
    const Out b44 = p44 * j44;
    if (!Kokkos::isfinite(b40) || !Kokkos::isfinite(b41) || !Kokkos::isfinite(b42) ||
        !Kokkos::isfinite(b43) || !Kokkos::isfinite(b44))
        return false;
    block(4, 0) = b40;
    block(4, 1) = b41;
    block(4, 2) = b42;
    block(4, 3) = b43;
    block(4, 4) = b44;
    return true;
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
    math::Matrix5<R> jacobian;
    if (!primitive_to_conservative_matrix(state, eos, jacobian)) return false;
    block = primitive * jacobian;
    for (const auto x : block.values)
        if (!Kokkos::isfinite(x)) return false;
    return true;
}

} // namespace krona::transport::viscous::detail
