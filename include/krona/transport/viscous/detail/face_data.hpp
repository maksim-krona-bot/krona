#pragma once

#include <krona/flow/flux.hpp>
#include <krona/flow/primitive.hpp>
#include <krona/numerics/viscous/flux.hpp>
#include <krona/transport/properties/types.hpp>

namespace krona::transport::viscous::detail {

namespace law = numerics::viscous;

template<class R> using Vector = math::Vector3<R>;
template<class R> using State = flow::Primitive<R, true>;

/// @brief Cartesian gradients at an evaluation point. Velocity component k is row k.
/// @tparam R Scalar type of the gradient components.
template<class R>
struct Gradients {
    Vector<R> u;           ///< Cartesian gradient of x-velocity `u`.
    Vector<R> v;           ///< Cartesian gradient of y-velocity `v`.
    Vector<R> w;           ///< Cartesian gradient of z-velocity `w`.
    Vector<R> temperature; ///< Cartesian gradient of temperature `T`.

    /// @brief Projects the velocity gradient tensor onto a displacement vector.
    /// @param offset Spatial offset from the gradient point.
    /// @return Linear velocity increment `grad(u) * offset`.
    KOKKOS_INLINE_FUNCTION Vector<R> velocity_increment(Vector<R> offset) const {
        return {u.dot(offset), v.dot(offset), w.dot(offset)};
    }
};

/// @brief Molecular coefficients held fixed during compact linearization.
/// @tparam R Scalar type of the viscosity and conductivity values.
template<class R>
struct Material {
    properties::Coefficients<R> molecular; ///< Dynamic viscosity and thermal conductivity at the face.
    R bulk = 0;                            ///< Uniform bulk viscosity.
};

/// @brief Prepared face state and gradients used by the local constitutive laws.
/// @tparam R Scalar type of all face quantities.
template<class R>
struct FaceData {
    Vector<R> normal;             ///< Unit normal pointing out of the owner cell.
    Vector<R> velocity;           ///< Face velocity used to compute viscous work.
    Gradients<R> gradients;       ///< Velocity and temperature gradients at the face.
    Material<R> material;         ///< Dynamic viscosity, bulk viscosity and thermal conductivity.
    R prescribed_heat = 0;        ///< Outward heat flux per unit area, used when heat_prescribed is true.
    bool heat_prescribed = false; ///< Uses prescribed_heat directly in the energy flux.
    bool free_slip = false;       ///< Removes tangential viscous traction at slip and symmetry faces.
};

/// @brief Reports whether a scalar is finite and strictly positive.
/// @tparam R Scalar type to test.
/// @param value Value to check.
/// @return True when `value > 0` and finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool positive(R value) {
    return value > R{0} && Kokkos::isfinite(value);
}

/// @brief Reports whether a primitive state has positive finite `p, T` and finite velocity.
/// @tparam R Scalar type of the primitive state.
/// @param q Primitive state `(p, u, v, w, T)`.
/// @return True if `q` is admissible.
template<class R>
KOKKOS_INLINE_FUNCTION bool valid(State<R> q) {
    return positive(q.pressure) && positive(q.temperature) && math::isfinite(q.velocity);
}

/// @brief Reports whether all velocity and temperature gradient components are finite.
/// @tparam R Scalar type of the gradients.
/// @param g Gradients to test.
/// @return True if every component of `g` is finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool valid(Gradients<R> g) {
    return math::isfinite(g.u) && math::isfinite(g.v) && math::isfinite(g.w) && math::isfinite(g.temperature);
}

/// @brief Applies the same slip projection to a traction and to its derivative.
/// @tparam R Scalar type of the vector and normal.
/// @param value Unprojected traction or traction derivative vector.
/// @param n Outward unit face normal.
/// @param free_slip When true, retains only the normal component of `value`.
/// @return Projected traction vector.
template<class R>
KOKKOS_INLINE_FUNCTION Vector<R> wall_traction(Vector<R> value, Vector<R> n, bool free_slip) {
    return free_slip ? n * (value.dot(n) / n.norm2()) : value;
}

/// @brief Evaluates viscous traction and outward heat flux per unit area on a prepared face.
/// @tparam R Scalar type used for constitutive laws.
/// @param face Prepared face geometry, gradients, and frozen material coefficients.
/// @return `numerics::viscous::Result` containing traction and outward heat flux.
template<class R>
KOKKOS_INLINE_FUNCTION auto surface(const FaceData<R>& face) {
    const auto g = face.gradients;
    const auto coefficients = face.material.molecular;
    const auto stress = law::NewtonianStress{}(
        law::velocity_gradient<R>(g.u, g.v, g.w), coefficients.dynamic_viscosity, face.material.bulk);
    if (!stress.valid())
        return law::Result<law::SurfaceTransport<R>>{{}, stress.status};

    // The face plan validates stored normals once in their geometry precision.
    const auto traction = wall_traction(stress.value * face.normal, face.normal, face.free_slip);
    const auto heat = face.heat_prescribed ? law::Result<R>{face.prescribed_heat}
        : law::FourierHeatFlux{}.from_normal_gradient(g.temperature.dot(face.normal), coefficients.thermal_conductivity);
    return law::surface_transport(law::Result<Vector<R>>{traction}, heat);
}

/// @brief Computes the outward viscous flux density `(0, -t, q_n - u_f . t)` for a prepared face.
/// @tparam R Scalar type used for the flux components.
/// @param face Prepared face data.
/// @return `numerics::viscous::Result` holding the 5-component outward viscous flux density.
template<class R>
KOKKOS_INLINE_FUNCTION auto outward_flux(const FaceData<R>& face) {
    return law::outward_flux<flow::Flux<R>>(surface(face), face.velocity);
}

} // namespace krona::transport::viscous::detail
