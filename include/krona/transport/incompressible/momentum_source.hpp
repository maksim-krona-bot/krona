#pragma once

#include <krona/mesh/device/mesh_view.hpp>
#include <krona/transport/incompressible/status.hpp>
#include <krona/transport/scalar/source/detail/components.hpp>

namespace krona::transport::incompressible {

/// @brief Integrates a vector body force over owned cells and adds it to the momentum residuals.
/// @tparam Real Arithmetic type of the integration.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam Rx Writable rank-one x-momentum residual view.
/// @tparam Ry Writable rank-one y-momentum residual view.
/// @tparam Rz Writable rank-one z-momentum residual view.
/// @tparam Source Device-callable returning body force per unit volume in one cell.
/// @tparam Status Open diagnostic batch registering `DiagnosticGroup`.
/// @param mesh Mesh view providing owned cell volumes.
/// @param r_x,r_y,r_z Owned momentum residual components to increment.
/// @param body_force Provider evaluated once per owned cell.
/// @param status Diagnostic batch used for the integration.
template<class Real, class Space, class Rx, class Ry, class Rz, class Source, class Status>
void add_momentum_body_force_async(mesh::device::MeshView<Space> mesh, Rx r_x, Ry r_y, Rz r_z,
                                   const Source& body_force, Status& status) {
    using Exec = typename Status::execution_space;

    mpi::guarded([&] {
        mpi::require(mesh.sizes.n_own >= 0 && mesh.has(mesh::device::MeshData::CellGeometry),
                     "Incompressible momentum source: attach cell geometry");
        const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
        const auto& volumes = mesh.geometry.cell_volume;
        scalar::detail::validate_view<Exec>(volumes, owned);
        if (owned == 0) return;
        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        scalar::detail::add_component_sources<Real, detail::AssemblyFlag::BadSystem>(
            exec, volumes, owned, fields::pack(r_x, r_y, r_z), body_force, flags);
    });
}

} // namespace krona::transport::incompressible
