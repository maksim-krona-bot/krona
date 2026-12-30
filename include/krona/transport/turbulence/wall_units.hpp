#pragma once

#include <krona/numerics/viscous/constitutive.hpp>

namespace krona::transport::turbulence {

/// @brief Resolved wall quantities at one no-slip face.
/// @tparam Real Arithmetic type for the stress and wall units.
template<class Real>
struct WallUnits {
    math::Vector3<Real> shear{}; ///< Fluid force on the wall per unit area, in Pa.
    Real friction_velocity{};    ///< Speed based on the magnitude of the shear stress.
    Real y_plus{};               ///< Wall-normal height of the owner centre in wall units.
    bool valid = false;          ///< False when a required input or result is invalid.
};

/// @brief Projects Newtonian traction onto a resolved wall and computes the local wall scales.
/// @tparam Real Arithmetic type for the velocity gradient and fluid properties.
/// @tparam Normal Unit normal in mesh precision.
/// @param gradient Velocity gradient at the boundary face.
/// @param outward Unit normal pointing out of the fluid.
/// @param height Normal distance from the owner centre to this face.
/// @param density,viscosity Wall density and molecular dynamic viscosity.
/// @return Wall quantities, with zero speed and y_plus at zero shear.
template<class Real, class Normal>
KOKKOS_INLINE_FUNCTION WallUnits<Real> wall_units(numerics::viscous::VelocityGradient<Real> gradient,
                                                  const Normal& outward, Real height, Real density, Real viscosity) {
    if (!(height > 0 && density > 0 && viscosity > 0) ||
        !Kokkos::isfinite(height) || !Kokkos::isfinite(density) || !Kokkos::isfinite(viscosity)) return {};
    const auto force = numerics::viscous::NewtonianStress{}.traction(gradient, outward, viscosity);
    if (!force.valid()) return {};
    const auto n = math::cast<Real>(outward);
    // Reverse the force on the fluid and remove the normal component.
    const auto shear = n.cross(n.cross(force.value));
    const Real speed = Kokkos::sqrt(shear.norm() / density);
    const Real y_plus = height * speed * density / viscosity;
    return {shear, speed, y_plus, Kokkos::isfinite(speed) && Kokkos::isfinite(y_plus)};
}

} // namespace krona::transport::turbulence
