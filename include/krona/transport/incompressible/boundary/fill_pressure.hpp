#pragma once

#include <krona/boundary/geometry_view.hpp>
#include <krona/boundary/patches.hpp>
#include <krona/boundary/scalar/face_value.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/status.hpp>

#include <cmath>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Fills extended boundary slots of a pressure or pressure-correction field from a scalar boundary view.
/// @tparam Space Memory space of the borrowed geometry view.
/// @tparam Real Floating-point arithmetic type matching the boundary view conditions.
/// @tparam Condition Concrete scalar boundary condition on the active patch.
/// @tparam FieldView Writable extended rank-one scalar field view.
/// @tparam Law Flux-to-gradient law (`NoFluxLaw` for Dirichlet/Neumann pressure projections).
/// @tparam Correction Explicit tangential correction policy.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class Condition, class FieldView, class Law, class Correction, class Flags>
struct FillPressureBoundaryKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh geometry used to build boundary contexts.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    Condition condition;                    ///< Scalar boundary condition assigned to the active patch.
    FieldView field;                        ///< Extended scalar field holding cells, ghosts, and boundary slots.
    Law law;                                ///< Optional flux law for `FixedFlux` conditions.
    Correction correction;                  ///< Explicit tangential correction policy.
    Flags flags;                            ///< Diagnostics for the open assembly batch.
    Real time;                              ///< Physical evaluation time passed to profile providers.

    /// @brief Evaluates the boundary face value and stores it at `c.extended_index`.
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        if (c.owner < 0 || c.owner >= n_own ||
            !Kokkos::isfinite(c.distance) || !(c.distance > Real{0})) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        boundary::scalar::fill_face_value<AssemblyFlag::BadBoundary, AssemblyFlag::BadSystem>(
            c, condition, field, law, correction, flags);
    }
};

} // namespace detail

/// @brief Populates extended boundary face slots of `p` or `p'` using a scalar boundary projection view.
/// @tparam PressureView `PressureProjectionView` or `boundary::scalar::Manager`.
/// @tparam FieldView Writable extended rank-one scalar view (`extent >= required_field_size()`).
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam Correction Explicit tangential correction policy (defaults to `NoCorrection`).
/// @tparam Law Flux-to-gradient law (defaults to `boundary::scalar::NoFluxLaw`).
/// @param pressure_view Finalized pressure or pressure-correction boundary view.
/// @param field Extended scalar field whose cell values are already populated (including ghosts).
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @param correction Explicit tangential correction (typically `GradientCorrection{grad}`).
/// @param time Physical evaluation time passed to profile providers.
/// @param law Optional flux law used only if `pressure_view` binds a `FixedFlux` patch.
/// @details Call after halo-exchanging `p'^{(k+1)}` and before calling `GradientOperator` when the gradient
/// scheme requires boundary face slots.
template<class PressureView, class FieldView, class Status,
         class Correction = numerics::gradient::NoCorrection,
         class Law = boundary::scalar::NoFluxLaw>
void fill_pressure_boundary_async(const PressureView& pressure_view, FieldView field, Status& status,
                                  Correction correction = {},
                                  std::type_identity_t<detail::scalar_boundary_real_t<PressureView>> time = 0,
                                  Law law = {}) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Space = typename std::remove_cvref_t<decltype(pressure_view.geometry_view())>::memory_space;
    using Real = detail::scalar_boundary_real_t<PressureView>;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible continuity: boundary geometry memory space is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(std::isfinite(time), "Incompressible continuity: time must be finite");
        const auto& exec = status.execution_space_instance();
        mpi::require(pressure_view.execution_space() == exec,
                     "Incompressible continuity: pressure boundary view execution instance mismatch");
        const LocalIndex n_own = [&] {
            if constexpr (requires { pressure_view.owned_cells(); })
                return static_cast<LocalIndex>(pressure_view.owned_cells());
            else if constexpr (requires { pressure_view.layout().owned_cells(); })
                return static_cast<LocalIndex>(pressure_view.layout().owned_cells());
            else
                return pressure_view.geometry_view().n_cells;
        }();
        transport::detail::validate_output<Exec>(field, pressure_view.required_field_size());
        detail::validate_correction_data<Exec>(correction, static_cast<std::size_t>(n_own));

        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        pressure_view.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/fill_pressure_boundary",
                Range(exec, range.begin, range.end),
                detail::FillPressureBoundaryKernel<Space, Real, C, FieldView, Law, Correction, Flags>{
                    pressure_view.geometry_view(), n_own, condition, field, law, correction, flags, time});
        });
    });
}

} // namespace krona::transport::incompressible
