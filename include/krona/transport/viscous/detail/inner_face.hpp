#pragma once

#include <krona/transport/viscous/detail/stencil_data.hpp>

namespace krona::transport::viscous::detail {

/// @brief Linearly interpolates between owner (`left`) and neighbour (`right`) values.
/// @tparam Value Scalar or vector type supporting scaling and addition.
/// @tparam R Scalar weight type.
/// @param left Owner value.
/// @param right Neighbour value.
/// @param weight Owner weight (`right` receives `1 - weight`).
/// @return Interpolated value `left * weight + right * (1 - weight)`.
template<class Value, class R>
KOKKOS_INLINE_FUNCTION Value interpolate(Value left, Value right, R weight) {
    return left * weight + right * (R{1} - weight);
}

/// @brief Keeps the interpolated tangential gradient and enforces the cell-centre difference along `d`.
/// @tparam R Scalar type of the gradient and geometry.
/// @param gradient Interpolated face gradient.
/// @param jump Difference `phi_neighbour - phi_owner`.
/// @param g Inner face geometry supplying normal, connection vector, and projected height.
/// @return Corrected face gradient satisfying `dot(grad_f, d) = jump`.
template<class R>
KOKKOS_INLINE_FUNCTION Vector<R> corrected_gradient(Vector<R> gradient, R jump, const InnerGeometry<R>& g) {
    return gradient + g.normal * ((jump - gradient.dot(g.connection)) / g.height);
}

/// @brief Builds an owner-oriented face with centrally interpolated primitive properties.
/// @tparam R Scalar type used for states, gradients, and material properties.
/// @tparam Properties Molecular viscosity and thermal conductivity policy.
/// @param g Inner face geometry oriented from owner to neighbour.
/// @param left Owner cell primitive state `(p, u, v, w, T)`.
/// @param right Neighbour cell primitive state `(p, u, v, w, T)`.
/// @param gl Owner cell Cartesian gradients.
/// @param gr Neighbour cell Cartesian gradients.
/// @param properties Property policy evaluated at the reconstructed face state.
/// @param bulk Uniform bulk viscosity.
/// @param result Receives the corrected gradients, face velocity, and frozen material coefficients.
/// @return True when geometry, states, gradients, and material coefficients are all valid.
template<class R, class Properties>
KOKKOS_INLINE_FUNCTION bool prepare_inner(const InnerGeometry<R>& g, State<R> left, State<R> right,
                                          Gradients<R> gl, Gradients<R> gr, 
                                          const Properties& properties, R bulk, FaceData<R>& result) {
    if (!positive(g.height) || !valid(left) || !valid(right) || !valid(gl) || !valid(gr)) return false;

    const R w = g.owner_weight;
    const Gradients<R> gf{interpolate(gl.u, gr.u, w), 
                          interpolate(gl.v, gr.v, w),
                          interpolate(gl.w, gr.w, w), 
                          interpolate(gl.temperature, gr.temperature, w)};
    State<R> face{interpolate(left.pressure, right.pressure, w),
                  interpolate(left.velocity, right.velocity, w) + gf.velocity_increment(g.skew),
                  interpolate(left.temperature, right.temperature, w)};
    const R corrected_temperature = face.temperature + gf.temperature.dot(g.skew);
    
    // Keep a positive face temperature if the explicit skew extrapolation overreaches.
    if (positive(corrected_temperature)) face.temperature = corrected_temperature;
    if (!valid(face)) return false;

    const auto du = right.velocity - left.velocity;
    const Gradients<R> gradients{corrected_gradient(gf.u, du.x, g), 
                                 corrected_gradient(gf.v, du.y, g),
                                 corrected_gradient(gf.w, du.z, g), 
                                 corrected_gradient(gf.temperature, right.temperature - left.temperature, g)};
    result = {g.normal, face.velocity, gradients, {properties.template evaluate<R>(face), bulk}};
    return result.material.molecular.valid() && valid(gradients);
}

} // namespace krona::transport::viscous::detail
