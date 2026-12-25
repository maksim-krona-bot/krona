#pragma once

#include <krona/boundary/physical/conditions.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/math/vector3.hpp>
#include <krona/mpi/error.hpp>
#include <krona/transport/incompressible/boundary/detail/common.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Convection inflow policy supplying one Cartesian velocity component for `boundary::physical` patches.
/// @tparam Density Device-callable returning positive face density `rho_f` at a `boundary::FaceContext<Real>`.
/// @details Compatible with `transport::scalar::convection::ConvectionOperator`. Uses the sample mass flow rate
/// supplied by the operator (`c.area` is the full face area at the centroid or the quadrature weight at a Gauss point),
/// so `un = mass_rate / (rho * c.area)` stays exact under both centroid and quadrature integration. Returns quiet NaN
/// on `BackflowMode::Reject`, `SlipWall`, `Symmetry`, or unsupported conditions so the convection batch flags `BadInflow`.
template<class Density>
struct VelocityInflow {
    std::size_t component = 0; ///< Cartesian velocity component index (`0` = x, `1` = y, `2` = z).
    Density density{};         ///< Positive face density provider used to resolve `PressureOutlet` backflow.

    /// @brief Evaluates the inflow velocity component when mass enters through a boundary face or quadrature point.
    /// @tparam Real Arithmetic type used by the convection kernel.
    /// @tparam Condition Direct or profiled physical boundary condition assigned to the patch.
    /// @param c Boundary face or quadrature-point context (`c.area` is face area or quadrature weight).
    /// @param condition Physical boundary condition for the active patch.
    /// @param mass_rate Signed outward mass flow rate at `c` computed by the convection operator.
    /// @return Prescribed velocity component, or quiet NaN if inflow is missing, rejected, or invalid.
    template<class Real, class Condition>
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c, const Condition& condition,
                                           Real mass_rate) const {
        KOKKOS_ASSERT(component < 3);
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if constexpr (detail::is_no_slip_wall<Numeric, Real> ||
                      std::is_same_v<Numeric, boundary::physical::VelocityInlet<Real>>) {
            return math::isfinite(numeric.velocity) ? numeric.velocity[component] : Kokkos::quiet_NaN_v<Real>;
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<Real>>) {
            math::Vector3<Real> backflow_velocity{};
            const Real un = detail::normal_speed_from_mass_rate(
                mass_rate, static_cast<Real>(density(c)), c.area);
            if (!detail::try_outlet_backflow_velocity(condition, c, un, backflow_velocity))
                return Kokkos::quiet_NaN_v<Real>;
            return backflow_velocity[component];
        } else {
            return Kokkos::quiet_NaN_v<Real>;
        }
    }
};

/// @brief Builds a `VelocityInflow` policy for one Cartesian momentum component.
/// @tparam Density Device-callable returning positive face density `rho_f` at a face context.
/// @param component Cartesian velocity component index (`0` = x, `1` = y, `2` = z).
/// @param density Positive face density provider used on `PressureOutlet` backflow.
/// @return `VelocityInflow<Density>` for the requested component.
template<class Density>
[[nodiscard]] VelocityInflow<Density> velocity_inflow(std::size_t component, Density density) {
    mpi::require(component < 3, "Incompressible boundary: velocity component index must be 0, 1, or 2");
    return {component, density};
}

/// @brief Convection inflow policy supplying fluid temperature for `boundary::physical` patches.
/// @details Compatible with `transport::scalar::convection::ConvectionOperator`. Returns the prescribed
/// temperature on `VelocityInlet`, `IsothermalWall`, and `PressureOutlet` under `DirectionTemperature`;
/// returns quiet NaN on every other patch so the convection batch flags `BadInflow`.
struct TemperatureInflow {
    /// @brief Evaluates the incoming temperature when mass enters through a boundary face.
    /// @tparam Real Arithmetic type used by the convection kernel.
    /// @tparam Condition Direct or profiled physical boundary condition assigned to the patch.
    /// @param c Boundary face context and evaluation time.
    /// @param condition Physical boundary condition for the active patch.
    /// @return Positive finite inflow temperature, or quiet NaN if missing or invalid.
    template<class Real, class Condition>
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c, const Condition& condition) const {
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if constexpr (std::is_same_v<Numeric, boundary::physical::VelocityInlet<Real>> ||
                      std::is_same_v<Numeric, boundary::physical::IsothermalWall<Real>>) {
            return (Kokkos::isfinite(numeric.temperature) && numeric.temperature > Real{0})
                ? numeric.temperature
                : Kokkos::quiet_NaN_v<Real>;
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<Real>>) {
            if (numeric.backflow.mode != boundary::physical::BackflowMode::DirectionTemperature ||
                !Kokkos::isfinite(numeric.pressure))
                return Kokkos::quiet_NaN_v<Real>;
            const Real t = numeric.backflow.temperature;
            return (Kokkos::isfinite(t) && t > Real{0}) ? t : Kokkos::quiet_NaN_v<Real>;
        } else {
            return Kokkos::quiet_NaN_v<Real>;
        }
    }
};

} // namespace krona::transport::incompressible
