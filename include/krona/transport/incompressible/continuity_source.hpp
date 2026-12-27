#pragma once

#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/balance/flux_residual.hpp>

namespace krona::transport::incompressible {

/// @brief Omits the density time derivative for constant-density flow.
using NoMassTimeDerivative = transport::balance::NoCellRate;

/// @brief Adds `-sum(m_f^*) - V_P * d(rho)/dt` to the pressure-correction RHS using cell gather.
/// @tparam Real Floating-point type used for the volumetric mass time-derivative term.
/// @tparam Space Kokkos memory space of the borrowed mesh and adjacency views.
/// @tparam RhsView Writable rank-one owned-cell RHS view (`extent == n_own`).
/// @tparam FluxView Readable rank-one signed face mass flow rate view (`extent >= n_faces`).
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam MassTimeDerivative `NoMassTimeDerivative` (default) or callable `d_rho_dt(std::size_t cell)`.
/// @param mesh Borrowed device mesh with grouped faces and `FaceCells`. A density time derivative also needs `CellGeometry`.
/// @param connectivity Cell-to-face adjacency (`CellFaces`) for owned cells.
/// @param rhs Initialized owned-cell pressure-correction RHS (incremented in place).
/// @param mass_flux Predicted signed face mass flow rates `m_f^*` (positive owner-to-neighbour / outward).
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @param mass_time_derivative Optional `d(rho)/dt` cell provider; defaults to `NoMassTimeDerivative{}` (constant density).
/// @details Uses atomic-free cell gather matching the repository's row-assembly pattern. Internal faces
/// add `-m_f^*` to the owner RHS and `+m_f^*` to the neighbour RHS. Under `NoMassTimeDerivative`,
/// the volumetric density-rate term is skipped at compile time.
template<class Real = ComputeReal, class Space, class RhsView, class FluxView, class Status,
         class MassTimeDerivative = NoMassTimeDerivative>
void add_continuity_source_async(mesh::device::MeshView<Space> mesh,
                                 mesh::device::AuxConnectivityView<Space> connectivity,
                                 RhsView rhs, FluxView mass_flux, Status& status,
                                 MassTimeDerivative mass_time_derivative = {}) {
    transport::balance::add_flux_residual_async<Real, DiagnosticGroup>(
        mesh, connectivity, rhs, mass_flux, status, mass_time_derivative);
}

} // namespace krona::transport::incompressible
