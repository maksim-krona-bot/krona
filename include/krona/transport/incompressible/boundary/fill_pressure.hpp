#pragma once

#include <krona/boundary/scalar/fill.hpp>
#include <krona/transport/incompressible/status.hpp>

namespace krona::transport::incompressible {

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
                                  typename PressureView::real_type time = 0,
                                  Law law = {}) {
    boundary::scalar::fill_component_async<DiagnosticGroup, detail::AssemblyFlag::BadBoundary,
                                            detail::AssemblyFlag::BadSystem>(
        pressure_view, field, status, law, correction, time);
}

} // namespace krona::transport::incompressible
