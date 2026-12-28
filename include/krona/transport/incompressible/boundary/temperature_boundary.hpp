#pragma once

#include <krona/boundary/projected_view.hpp>
#include <krona/boundary/scalar/conditions.hpp>
#include <krona/transport/incompressible/boundary/convection_inflow.hpp>
#include <krona/transport/scalar/convection/types.hpp>

#include <type_traits>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Samples a prescribed temperature or outward heat flux at the current face and time.
/// @tparam Real Arithmetic type of the physical model.
/// @tparam Condition Physical condition with constant or profiled data.
template<class Real, class Condition>
struct ThermalValue {
    Condition condition; ///< Physical patch data, including providers.

    /// @brief Evaluates the thermal part of the condition.
    /// @param c Boundary face and evaluation time.
    /// @return Outward heat flux for a heat-flux wall, otherwise the prescribed temperature.
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c) const {
        using Numeric = boundary::physical::condition_type_t<Condition>;
        if constexpr (std::is_same_v<Numeric, boundary::physical::HeatFluxWall<Real>>)
            return boundary::physical::sample_condition(condition, c).flux;
        else
            return TemperatureInflow{}(c, condition);
    }
};

/// @brief Keeps outlet backflow data separate from the zero-gradient diffusion relation.
/// @tparam Real Arithmetic type of the physical model.
/// @tparam Condition Direct or profiled pressure outlet.
template<class Real, class Condition>
struct OutletTemperature {
    Condition outlet; ///< Sampled for convection only when mass enters through the outlet.

    /// @brief Extrapolates temperature with no diffusive heat flux.
    /// @param c Boundary face and evaluation time.
    /// @param increment Explicit tangential correction.
    /// @return Scalar face relation for zero normal derivative.
    KOKKOS_INLINE_FUNCTION auto operator()(const boundary::FaceContext<Real>& c, Real increment = 0) const {
        return boundary::scalar::NormalGradient<Real>{}(c, increment);
    }
};

/// @brief Maps incompressible physical conditions to scalar energy conditions.
/// @tparam Real Arithmetic type of the physical model.
template<class Real>
struct ProjectTemperature {
    /// @brief Emits one scalar condition for the current patch.
    /// @tparam Condition Physical boundary condition type.
    /// @tparam Emit Host callback receiving the projected condition.
    /// @param condition Constant or profiled physical data.
    /// @param emit Consumer of the scalar condition.
    template<class Condition, class Emit>
    void operator()(const Condition& condition, const Emit& emit) const {
        using Numeric = boundary::physical::condition_type_t<Condition>;
        if constexpr (std::is_same_v<Numeric, boundary::physical::VelocityInlet<Real>> ||
                      std::is_same_v<Numeric, boundary::physical::IsothermalWall<Real>>) {
            emit(boundary::scalar::fixed_value<Real>(ThermalValue<Real, Condition>{condition}));
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::HeatFluxWall<Real>>) {
            emit(boundary::scalar::fixed_flux<Real>(ThermalValue<Real, Condition>{condition}));
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<Real>>) {
            emit(OutletTemperature<Real, Condition>{condition});
        } else if constexpr (is_slip_or_symmetry<Numeric, Real> ||
                             std::is_same_v<Numeric, boundary::physical::AdiabaticWall<Real>>) {
            emit(boundary::scalar::NormalGradient<Real>{});
        } else {
            mpi::fatal("Incompressible boundary: unsupported condition for temperature projection");
        }
    }
};

} // namespace detail

/// @brief Uses fixed scalar values at inlets and physical backflow data at projected outlets.
struct TemperatureBoundaryInflow : scalar::convection::FixedValueInflow {
    using scalar::convection::FixedValueInflow::operator();

    /// @brief Reads the backflow temperature only for inward convective flux.
    /// @tparam Real Arithmetic type of the boundary context.
    /// @tparam Condition Direct or profiled pressure outlet.
    /// @param c Boundary face and evaluation time.
    /// @param condition Projected outlet retaining the original physical data.
    /// @return Backflow temperature or NaN when backflow is rejected or invalid.
    template<class Real, class Condition>
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c,
                                           const detail::OutletTemperature<Real, Condition>& condition) const {
        return TemperatureInflow{}(c, condition.outlet);
    }
};

/// @brief Borrows the thermal conditions of a physical incompressible boundary manager.
/// @tparam Manager Physical boundary manager with temperature data.
/// @param manager Finalized manager that must outlive the view.
/// @return Scalar boundary view for use with `TemperatureBoundaryInflow`.
template<class Manager>
[[nodiscard]] auto temperature_boundary_view(const Manager& manager) {
    return boundary::ProjectedView{manager, detail::ProjectTemperature<typename Manager::real_type>{}};
}

/// @brief Prevents a dangling projection over a temporary manager.
/// @tparam Manager Physical boundary manager type.
template<class Manager>
void temperature_boundary_view(const Manager&&) = delete;

} // namespace krona::transport::incompressible
