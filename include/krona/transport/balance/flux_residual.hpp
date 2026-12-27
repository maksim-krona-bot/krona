#pragma once

#include <krona/transport/balance/detail/flux_residual.hpp>
#include <krona/transport/detail/views.hpp>
#include <krona/transport/balance/status.hpp>

namespace krona::transport::balance {

/// @brief Adds the negative net outward flux and optional negative volume times rate to each owned row.
/// @tparam Real Arithmetic type for the cell rate and volume.
/// @tparam Group Diagnostic group with a BadSystem slot for invalid data or overflow.
/// @tparam Space Memory space of the local mesh and adjacency.
/// @tparam Output Writable rank-one owned-cell view, possibly a strided block component.
/// @tparam Flux Readable rank-one view with one integrated value per local face.
/// @tparam Status Diagnostic batch registering Group.
/// @tparam Rate Device callable rate(cell) per unit volume, or NoCellRate.
/// @param mesh Grouped mesh with FaceCells. Only a volumetric rate requires CellGeometry.
/// @param connectivity Complete CellFaces rows for owned cells.
/// @param output Initialized residual with exactly n_own entries, disjoint from the inputs.
/// @param flux Integrated rates in owner-outward orientation, including MPI interfaces.
/// @param status Open batch providing the execution instance and flags.
/// @param rate Optional local accumulation rate to subtract. The caller owns its storage.
template<class Real = ComputeReal, class Group = DiagnosticGroup, class Space, class Output,
         class Flux, class Status, class Rate = NoCellRate>
void add_flux_residual_async(mesh::device::MeshView<Space> mesh,
                             mesh::device::AuxConnectivityView<Space> connectivity,
                             Output output, Flux flux, Status& status, Rate rate = {}) {
    using Exec = typename Status::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    static_assert(std::is_floating_point_v<Real>);
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible);

    mpi::guarded([&] {
        constexpr auto label = "Transport flux residual";
        transport::detail::validate_face_connectivity(mesh, label);
        transport::detail::validate_cell_faces(mesh, connectivity, mesh.sizes.n_own > 0, label);
        const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
        transport::detail::validate_output<Exec>(output, owned);
        transport::detail::validate_view<Exec>(flux, static_cast<std::size_t>(mesh.sizes.n_faces));
        mpi::require(output.extent(0) == owned, "Transport flux residual: expected one output per owned cell");
        if (owned == 0) return;
        mpi::require(static_cast<const void*>(output.data()) != static_cast<const void*>(flux.data()),
                     "Transport flux residual: output and flux must not overlap");
        if constexpr (!std::is_same_v<Rate, NoCellRate>) {
            mpi::require(mesh.has(mesh::device::MeshData::CellGeometry),
                         "Transport flux residual: a volumetric rate requires cell geometry");
            transport::detail::validate_view<Exec>(mesh.geometry.cell_volume, owned);
            transport::detail::validate_provider<Exec>(rate, owned);
        }
        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<Group>(exec);
        Kokkos::parallel_for("transport/add_flux_residual", Range(exec, 0, mesh.sizes.n_own),
            detail::AddFluxResidual<Space, Real, Output, Flux, Rate, decltype(flags)>{
                mesh, connectivity, output, flux, rate, flags});
    });
}

} // namespace krona::transport::balance
