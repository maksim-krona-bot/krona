#pragma once

#include <krona/numerics/riemann/types.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_NumericTraits.hpp>

namespace krona::numerics::riemann::detail {

/// @brief Checks that all three components of a vector are finite.
/// @tparam R Floating-point scalar type.
/// @param v Vector to inspect.
/// @return True if x, y and z are finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool finite(Vector<R> v) {
    return Kokkos::isfinite(v.x) && Kokkos::isfinite(v.y) && Kokkos::isfinite(v.z);
}

/// @brief Checks that all five components of a flux are finite.
/// @tparam R Floating-point scalar type.
/// @param flux Flux to inspect.
/// @return True if mass, momentum and energy are finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool finite(flow::Flux<R> flux) {
    return Kokkos::isfinite(flux.mass) && finite(flux.momentum) && Kokkos::isfinite(flux.energy);
}

/// @brief Checks that all five components of a conservative state are finite.
/// @tparam R Floating-point scalar type.
/// @param u Conservative state to inspect.
/// @return True if density, momentum and total energy density are finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool finite(flow::Conservative<R> u) {
    return Kokkos::isfinite(u.density) && finite(u.momentum) && Kokkos::isfinite(u.total_energy_density);
}

/// @brief Checks the side data shared by all solvers. The sign of e depends on its reference.
/// @tparam R Floating-point scalar type.
/// @param s Prepared Euler state to validate.
/// @return True if density, pressure and sound speed are finite positive and velocity/energy are finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool valid(State<R> s) {
    return Kokkos::isfinite(s.density) && s.density > R{0} && finite(s.velocity) &&
           Kokkos::isfinite(s.pressure) && s.pressure > R{0} && Kokkos::isfinite(s.internal_energy) &&
           Kokkos::isfinite(s.sound_speed) && s.sound_speed > R{0};
}

/// @brief Reports a solver failure and marks unusable numerical outputs with NaNs.
/// @tparam R Floating-point scalar type.
/// @param status Failure status to record.
/// @return Result filled with quiet NaNs and the supplied status.
template<class R>
KOKKOS_INLINE_FUNCTION Result<R> failure(Status status) {
    const R nan = Kokkos::quiet_NaN_v<R>;
    return {{nan, {nan, nan, nan}, nan}, nan, status};
}

/// @brief Checks a unit normal, allowing for rounding in the mesh geometry.
/// @tparam R Floating-point scalar type.
/// @param n Candidate unit normal vector.
/// @return True if n is finite and |n|^2 is within tolerance of 1.
template<class R>
KOKKOS_INLINE_FUNCTION bool unit(Vector<R> n) {
    const R norm = n.norm2();
    const R tolerance = R{128} * (Kokkos::epsilon_v<R> + static_cast<R>(Kokkos::epsilon_v<GeometryReal>));
    return finite(n) && Kokkos::isfinite(norm) && Kokkos::abs(norm - R{1}) <= tolerance;
}

/// @brief Checks face geometry and both sides using precomputed conservative states.
/// @tparam R Floating-point scalar type.
/// @param l Left Riemann state.
/// @param r Right Riemann state.
/// @param cl Conservative densities matching `l`.
/// @param cr Conservative densities matching `r`.
/// @param n Unit normal from left to right.
/// @return Status::Success, Status::InvalidNormal, or Status::InvalidState.
template<class R>
KOKKOS_INLINE_FUNCTION Status input_status(State<R> l, State<R> r, flow::Conservative<R> cl,
                                           flow::Conservative<R> cr, Vector<R> n) {
    if (!unit(n)) return Status::InvalidNormal;
    if (!valid(l) || !valid(r) || !finite(cl) || !finite(cr))
        return Status::InvalidState;
    return Status::Success;
}

/// @brief Checks the face geometry and both sides, including the conversion to densities.
/// @tparam R Floating-point scalar type.
/// @param l Left Riemann state.
/// @param r Right Riemann state.
/// @param n Unit normal from left to right.
/// @return Status::Success, Status::InvalidNormal, or Status::InvalidState.
template<class R>
KOKKOS_INLINE_FUNCTION Status input_status(State<R> l, State<R> r, Vector<R> n) {
    if (!unit(n)) return Status::InvalidNormal;
    if (!valid(l) || !valid(r) || !finite(conservative(l)) || !finite(conservative(r)))
        return Status::InvalidState;
    return Status::Success;
}

/// @brief Packages the flux only when its entries and the CFL speed are usable.
/// @tparam R Floating-point scalar type.
/// @param flux Computed numerical flux density.
/// @param speed Estimated maximum wave speed for CFL.
/// @return Result with Status::Success, or a NaN Result with Status::NonfiniteFlux.
template<class R>
KOKKOS_INLINE_FUNCTION Result<R> finish(flow::Flux<R> flux, R speed) {
    if (!finite(flux) || !Kokkos::isfinite(speed) || !(speed > R{0}))
        return failure<R>(Status::NonfiniteFlux);
    return {flux, speed, Status::Success};
}

} // namespace krona::numerics::riemann::detail
