#pragma once

#include <krona/boundary/physical/evaluate.hpp>
#include <krona/boundary/physical/models.hpp>
#include <krona/boundary/physical/relations.hpp>
#include <krona/boundary/scalar/conditions.hpp>
#include <krona/math/vector3.hpp>
#include <krona/transport/scalar/diffusion/detail/correction.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <type_traits>

namespace krona::transport::incompressible::detail {

/// @brief Extracts the floating-point scalar type configured on a physical boundary manager.
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
template<class Manager>
using boundary_real_t = std::remove_cvref_t<decltype(Manager::state_type::pressure)>;

/// @brief True for no-slip wall conditions (`AdiabaticWall`, `IsothermalWall`, `HeatFluxWall`).
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Floating-point type of the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_no_slip_wall =
    std::is_same_v<Numeric, boundary::physical::AdiabaticWall<Real>> ||
    std::is_same_v<Numeric, boundary::physical::IsothermalWall<Real>> ||
    std::is_same_v<Numeric, boundary::physical::HeatFluxWall<Real>>;

/// @brief True for slip walls and symmetry planes.
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Floating-point type of the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_slip_or_symmetry =
    std::is_same_v<Numeric, boundary::physical::SlipWall<Real>> ||
    std::is_same_v<Numeric, boundary::physical::Symmetry>;

/// @brief True for built-in conditions that admit a zero-gradient pressure projection.
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Floating-point type of the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_neumann_pressure_condition =
    is_no_slip_wall<Numeric, Real> ||
    is_slip_or_symmetry<Numeric, Real> ||
    std::is_same_v<Numeric, boundary::physical::VelocityInlet<Real>>;

/// @brief True for all built-in incompressible physical boundary conditions.
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Floating-point type of the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_incompressible_condition =
    is_neumann_pressure_condition<Numeric, Real> ||
    std::is_same_v<Numeric, boundary::physical::PressureOutlet<Real>>;

/// @brief Device error sink that records whether `boundary::physical::evaluate_face` failed without aborting.
struct EvaluationErrors {
    bool* bad = nullptr; ///< Set to `true` on any boundary evaluation failure.

    /// @brief Records a boundary evaluation failure.
    KOKKOS_INLINE_FUNCTION void fail(boundary::physical::Error, const char*) const { *bad = true; }

    /// @brief Reports whether a failure was recorded.
    /// @return True if `fail()` has been called.
    KOKKOS_INLINE_FUNCTION bool failed() const { return *bad; }
};

/// @brief Converts a signed mass flow rate, density, and face area (or quadrature weight) to outward normal velocity.
/// @tparam Real Floating-point type of the calculation.
/// @param mass_rate Signed outward mass flow rate at the sample (weighted by `area` under quadrature).
/// @param rho Positive face density at the sample.
/// @param area Face area at the centroid or area weight at a quadrature point.
/// @return Signed outward normal velocity `mass_rate / (rho * area)`, or quiet NaN on invalid inputs.
template<class Real>
KOKKOS_INLINE_FUNCTION Real normal_speed_from_mass_rate(Real mass_rate, Real rho, Real area) {
    const Real denom = rho * area;
    if (!Kokkos::isfinite(mass_rate) || !Kokkos::isfinite(rho) || !(rho > Real{0}) ||
        !Kokkos::isfinite(area) || !(area > Real{0}) || !Kokkos::isfinite(denom) || !(denom > Real{0}))
        return Kokkos::quiet_NaN_v<Real>;
    return mass_rate / denom;
}

/// @brief Evaluates the backflow velocity at a `PressureOutlet` using `boundary::physical::evaluate_face`.
/// @tparam Real Floating-point type of the boundary calculation.
/// @tparam Condition Direct or profiled `PressureOutlet<Real>`.
/// @param condition Outlet condition assigned to the patch.
/// @param c Boundary face context with outward unit normal and evaluation time.
/// @param normal_speed Signed outward normal velocity (`< 0` on reverse flow).
/// @param velocity_out Receives the evaluated Cartesian backflow velocity on success.
/// @return True when backflow is allowed and valid; false under `Reject` or invalid direction/parameters.
template<class Real, class Condition>
KOKKOS_INLINE_FUNCTION bool try_outlet_backflow_velocity(const Condition& condition,
                                                         const boundary::FaceContext<Real>& c,
                                                         Real normal_speed,
                                                         math::Vector3<Real>& velocity_out) {
    if (!Kokkos::isfinite(normal_speed) || !(normal_speed < Real{0})) return false;
    bool bad = false;
    const boundary::physical::Incompressible<thermodynamics::ConstantDensity<Real>, false> model{{Real{1}}};
    const flow::Primitive<Real, false> inside{Real{0}, boundary::physical::normal(c) * normal_speed};
    const auto face = boundary::physical::evaluate_face(
        condition, c, inside, model, boundary::scalar::NoFluxLaw{},
        boundary::physical::Corrections<>{}, EvaluationErrors{&bad});
    if (bad || !math::isfinite(face.velocity)) return false;
    velocity_out = face.velocity;
    return true;
}

/// @brief Runs optional host validation on a velocity correction or its underlying gradients.
/// @tparam Exec Kokkos execution space that will execute the boundary kernels.
/// @tparam Correction Velocity correction with an optional validation hook or three scalar corrections.
/// @param correction Correction instance to check.
/// @param n_own Number of owned cells on this rank.
template<class Exec, class Correction>
void validate_velocity_correction(const Correction& correction, std::size_t n_own) {
    if constexpr (requires { correction.template validate<Exec>(n_own); }) {
        mpi::guarded([&] { correction.template validate<Exec>(n_own); });
    } else if constexpr (requires { correction.x; correction.y; correction.z; }) {
        scalar::diffusion::detail::validate_correction_data<Exec>(correction.x, n_own);
        scalar::diffusion::detail::validate_correction_data<Exec>(correction.y, n_own);
        scalar::diffusion::detail::validate_correction_data<Exec>(correction.z, n_own);
    } else {
        scalar::diffusion::detail::validate_correction_data<Exec>(correction, n_own);
    }
}

} // namespace krona::transport::incompressible::detail
