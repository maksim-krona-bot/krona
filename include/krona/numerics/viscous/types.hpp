#pragma once

#include <krona/execution/types.hpp>
#include <krona/math/symmetric_tensor3.hpp>
#include <type_traits>

namespace krona::numerics::viscous {

/// @brief Three Cartesian velocity gradients in row order: grad(u), grad(v), grad(w).
/// @tparam Real Scalar used for the derivatives and constitutive arithmetic.
template<class Real = ComputeReal>
struct VelocityGradient {
    static_assert(std::is_floating_point_v<Real>);
    Real du_dx = 0, du_dy = 0, du_dz = 0; ///< Derivatives of the x-velocity component.
    Real dv_dx = 0, dv_dy = 0, dv_dz = 0; ///< Derivatives of the y-velocity component.
    Real dw_dx = 0, dw_dy = 0, dw_dz = 0; ///< Derivatives of the z-velocity component.
};

/// @brief Forms the rows of the velocity gradient from three Cartesian vectors.
/// @tparam Real Floating-point scalar type of the returned gradient.
/// @tparam U,V,W Vector types exposing x, y and z members.
/// @param u Gradient vector of the x-velocity component.
/// @param v Gradient vector of the y-velocity component.
/// @param w Gradient vector of the z-velocity component.
/// @return VelocityGradient with rows (u, v, w) converted to Real.
template<class Real = ComputeReal, class U, class V, class W>
KOKKOS_INLINE_FUNCTION VelocityGradient<Real> velocity_gradient(const U& u, const V& v, const W& w) {
    return {static_cast<Real>(u.x), static_cast<Real>(u.y), static_cast<Real>(u.z),
            static_cast<Real>(v.x), static_cast<Real>(v.y), static_cast<Real>(v.z),
            static_cast<Real>(w.x), static_cast<Real>(w.y), static_cast<Real>(w.z)};
}

/// @brief Symmetric viscous stress with the pressure term omitted.
/// @tparam Real Floating-point scalar type of the tensor entries.
template<class Real = ComputeReal>
using SymmetricStress = math::SymmetricTensor3<Real>;

/// @brief Traction tau*n using the supplied normal.
/// @tparam Real Floating-point scalar type of the vector components.
template<class Real = ComputeReal>
using Traction = math::Vector3<Real>;

/// @brief Momentum traction and outward Fourier heat flow per unit area.
/// @tparam Real Floating-point scalar type of the surface densities.
template<class Real = ComputeReal>
struct SurfaceTransport {
    Traction<Real> traction{};   ///< Viscous traction tau*n per unit area.
    Real outward_heat_flux = 0;  ///< Outward Fourier heat flux q*n per unit area.
};

/// @brief Reports whether a local viscous evaluation succeeded or why it failed.
enum class Status {
    Success,            ///< Evaluation succeeded with finite outputs.
    InvalidGradient,    ///< Velocity or temperature gradient contains nonfinite entries.
    InvalidCoefficient, ///< Viscosity or thermal conductivity is negative or nonfinite.
    InvalidNormal,      ///< Normal vector is nonfinite or not unit length.
    InvalidStress,      ///< Supplied stress tensor contains nonfinite entries.
    InvalidVelocity,    ///< Face velocity contains nonfinite entries.
    InvalidArea,        ///< Face area is nonpositive or nonfinite.
    NonfiniteResult     ///< Computed result overflowed or became nonfinite.
};

/// @brief A constitutive value or an error for the calling kernel to handle.
/// @tparam Value Type of the computed physical quantity.
template<class Value>
struct Result {
    Value value{};                   ///< Computed value, or NaN-filled on failure.
    Status status = Status::Success; ///< Outcome of the constitutive evaluation.

    /// @brief Reports whether value is usable.
    /// @return True when status is Status::Success.
    KOKKOS_INLINE_FUNCTION bool valid() const { return status == Status::Success; }
};

} // namespace krona::numerics::viscous
