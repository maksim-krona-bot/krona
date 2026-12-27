#pragma once

#include <krona/transport/incompressible/boundary/detail/common.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>

#include <cstddef>

namespace krona::transport::incompressible::detail {

/// @brief Interpolates a 3D cell velocity vector across an interior face using owner weight `w_o`.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Ux Readable rank-one x-velocity view.
/// @tparam Uy Readable rank-one y-velocity view.
/// @tparam Uz Readable rank-one z-velocity view.
/// @param u_x Cell x-velocity view.
/// @param u_y Cell y-velocity view.
/// @param u_z Cell z-velocity view.
/// @param o Local owner cell index.
/// @param n Local neighbour cell index (owned or MPI ghost).
/// @param w_o Geometric owner interpolation weight in `[0, 1]`.
/// @return Interpolated face velocity vector `w_o * u_o + (1 - w_o) * u_n`.
template<class Real, class Ux, class Uy, class Uz>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> interpolate_velocity(
    const Ux& u_x, const Uy& u_y, const Uz& u_z,
    std::size_t o, std::size_t n, Real w_o) {
    const Real w_n = Real{1} - w_o;
    const math::Vector3<Real> u_o{static_cast<Real>(u_x(o)), static_cast<Real>(u_y(o)), static_cast<Real>(u_z(o))};
    const math::Vector3<Real> u_n{static_cast<Real>(u_x(n)), static_cast<Real>(u_y(n)), static_cast<Real>(u_z(n))};
    return u_o * w_o + u_n * w_n;
}

/// @brief Stores the mass flux prescribed by a velocity inlet, wall, or symmetry condition.
/// @tparam Real Arithmetic type of the face flux.
/// @tparam Numeric Sampled numeric boundary condition.
/// @tparam Output Writable rank-one face flux view.
/// @tparam Flags Device diagnostics for the active batch.
/// @param output Signed face flux buffer.
/// @param face Local face index in the output buffer.
/// @param condition Sampled condition for this face.
/// @param c Boundary geometry and outward normal.
/// @param density Positive face density.
/// @param flags Diagnostics for invalid conditions or flux values.
template<class Real, class Numeric, class Output, class Flags>
KOKKOS_INLINE_FUNCTION void store_prescribed_boundary_mass_flux(
    Output output, std::size_t face, const Numeric& condition,
    const boundary::FaceContext<Real>& c, Real density, Flags flags) {
    if constexpr (std::is_same_v<Numeric, boundary::physical::Symmetry>) {
        store_checked(output, face, Real{0}, flags);
    } else {
        const auto velocity = math::cast<Real>(condition.velocity);
        if (!math::isfinite(velocity)) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        store_checked(output, face, density * c.area * velocity.dot(boundary::physical::normal(c)), flags);
    }
}

} // namespace krona::transport::incompressible::detail
