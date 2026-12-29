#pragma once

#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/projected_view.hpp>
#include <krona/transport/scalar/convection/types.hpp>

#include <type_traits>
#include <utility>
#include <variant>

namespace krona::transport::turbulence {

namespace detail {

/// @brief Checks the flow condition before reading a turbulence value on reverse flow.
/// @tparam Condition Physical pressure outlet, possibly with a time-dependent profile.
/// @tparam Provider Number or device profile for the incoming scalar.
template<class Condition, class Provider>
struct BackflowValue {
    Condition outlet; ///< Supplies the physical backflow mode at the current face.
    Provider value;   ///< Prescribed value of this turbulence variable.

    /// @brief Checks the scalar profile against the local outlet range.
    /// @tparam Exec Execution space that will read the profile.
    /// @param range Faces belonging to this outlet.
    template<class Exec>
    void validate(boundary::PatchRange range) const { boundary::profile::validate<Exec>(value, range); }

    /// @brief Samples both profiles at the same point and time.
    /// @tparam Real Face arithmetic type.
    /// @param c Face or quadrature point with inward mass flux.
    /// @return Incoming value, or NaN for the convection diagnostics if the outlet forbids backflow.
    template<class Real>
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c) const {
        using Mode = boundary::physical::BackflowMode;
        const auto data = boundary::physical::sample_condition(outlet, c);
        const auto mode = data.backflow.mode;
        if (!Kokkos::isfinite(data.pressure) || (mode != Mode::DirectionTemperature && mode != Mode::TotalConditions))
            return Kokkos::quiet_NaN_v<Real>;
        return static_cast<Real>(boundary::profile::sample(value, c));
    }
};

/// @brief Uses one value everywhere or lets a host callback choose a profile for each patch.
/// @tparam Data A single value, a profile or a host callback taking (range, emit).
/// @tparam Emit Callback accepting the selected data for this patch.
/// @param data Inputs for one kind of physical boundary.
/// @param range Current local patch.
/// @param emit Passes the selected data to the projection.
template<class Data, class Emit>
void select_patch(const Data& data, boundary::PatchRange range, const Emit& emit) {
    if constexpr (requires { data(range, emit); }) data(range, emit);
    else emit(data);
}

/// @brief Maps each physical patch to a scalar condition for one turbulence equation.
/// @tparam Real Arithmetic type of the physical manager.
/// @tparam Wall Scalar wall condition or a host callback that selects one.
/// @tparam Inlet,Backflow Values, profiles or host callbacks for the two ways fluid can enter.
template<class Real, class Wall, class Inlet, class Backflow>
struct ProjectVariable {
    Wall wall;         ///< Model-specific condition on no-slip walls.
    Inlet inlet;       ///< Prescribed inlet and ambient values.
    Backflow backflow; ///< Data for reverse flow through pressure outlets.

    /// @brief Selects the scalar relation on the host. The device samples the profiles later.
    /// @tparam Condition Physical patch type, possibly profiled.
    /// @tparam Emit Callback supplied by ProjectedView.
    /// @param condition Physical binding for this patch.
    /// @param range Local faces covered by the binding.
    /// @param emit Receives exactly one scalar condition.
    template<class Condition, class Emit>
    void operator()(const Condition& condition, boundary::PatchRange range, const Emit& emit) const {
        namespace bp = boundary::physical;
        namespace bs = boundary::scalar;
        using C = bp::condition_type_t<Condition>;
        if constexpr (bp::is_no_slip_wall<C, Real>) {
            select_patch(wall, range, emit);
        } else if constexpr (bp::is_slip_or_symmetry<C, Real> || std::is_same_v<C, bp::SupersonicOutlet>) {
            emit(bs::NormalGradient<Real>{});
        } else if constexpr (std::is_same_v<C, bp::PressureOutlet<Real>>) {
            if constexpr (std::is_same_v<Backflow, std::monostate>) {
                emit(bs::NormalGradient<Real>{});
            } else {
                select_patch(backflow, range, [&](const auto& value) {
                    emit(scalar::convection::Outlet{BackflowValue{condition, value}});
                });
            }
        } else if constexpr (std::is_same_v<C, bp::VelocityInlet<Real>> ||
                             std::is_same_v<C, bp::TotalConditionsInlet<Real>> ||
                             std::is_same_v<C, bp::SupersonicInlet<Real>> ||
                             std::is_same_v<C, bp::FarField<Real>>) {
            if constexpr (std::is_same_v<Inlet, std::monostate>) {
                mpi::fatal("Turbulence boundary: missing inlet or far-field value");
            } else {
                select_patch(inlet, range, [&](const auto& value) {
                    if constexpr (std::is_same_v<C, bp::FarField<Real>>)
                        emit(scalar::convection::Outlet{value});
                    else
                        emit(bs::fixed_value<Real>(value));
                });
            }
        } else {
            mpi::fatal("Turbulence boundary: unsupported physical condition");
        }
    }
};

} // namespace detail

/// @brief Borrows the flow patches and projects them onto one scalar equation.
/// @tparam Manager Physical boundary manager that stays at a fixed address.
/// @tparam Wall Scalar condition or patch selector for no-slip walls.
/// @tparam Inlet,Backflow Numbers, device profiles or host patch selectors.
/// @param manager Finalize this manager before using the view.
/// @param wall Condition for this variable at a no-slip wall.
/// @param inlet Prescribed inlet value. Far-field faces read it only on inflow.
/// @param backflow Incoming value at pressure outlets. Omitting it rejects reverse flow.
/// @return View for scalar gradients, diffusion and convection with the default inflow policy.
template<class Manager, class Wall, class Inlet = std::monostate, class Backflow = std::monostate>
[[nodiscard]] auto boundary_view(const Manager& manager, Wall wall, Inlet inlet = {}, Backflow backflow = {}) {
    using Project = detail::ProjectVariable<typename Manager::real_type, Wall, Inlet, Backflow>;
    return boundary::ProjectedView{manager, Project{std::move(wall), std::move(inlet), std::move(backflow)}};
}

/// @brief Prevents borrowing a temporary manager.
/// @tparam Manager Physical manager type.
/// @tparam Args Wall condition and optional inlet and backflow data.
template<class Manager, class... Args>
void boundary_view(const Manager&&, Args&&...) = delete;

} // namespace krona::transport::turbulence
