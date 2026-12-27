#pragma once

#include <krona/transport/assembly/validation.hpp>
#include <krona/transport/balance/detail/flux_jacobian.hpp>
#include <krona/transport/balance/status.hpp>

namespace krona::transport::balance {

/// @brief Two-cell derivatives of a face-integrated flux, positive out of its owner.
/// @tparam Real Floating-point storage type.
/// @tparam Rows Number of flux equations.
/// @tparam Columns Number of variables in each cell.
template<class Real, std::size_t Rows, std::size_t Columns>
struct FaceJacobian {
    using block_type = math::StaticMatrix<Real, Rows, Columns>; ///< Local derivative shape.
    block_type owner;     ///< Derivative with respect to owner variables, including any boundary closure.
    block_type neighbour; ///< Derivative with respect to neighbour variables. Ignored on boundary faces.
};

/// @brief Adds the derivative of the outward flux sum to an initialized matrix.
/// @details With residual R = source - sum(outward fluxes), this contributes to A = -dR/dq.
/// The caller supplies boundary derivatives and current ghost data. Each owned row visits
/// its faces independently, so an internal face is evaluated twice. No other rows are written.
/// @tparam Space Device memory space of the grouped mesh and incidence rows.
/// @tparam Target Block view with one row per selected equation and one column per selected variable.
/// @tparam Status Open batch registering the balance diagnostic group.
/// @tparam Derivative Device callable returning FaceJacobian for a local face index.
/// @param mesh Mesh with grouped FaceCells. Face areas are already included in the derivatives.
/// @param connectivity Complete CellFaces rows for the owned cells.
/// @param target Matrix slice sharing the local numbering and entry map of the mesh.
/// @param status Diagnostic batch supplying the execution instance and device flags.
/// @param derivative Pure face provider. Keep its inputs alive and disjoint from the matrix until completion.
template<class Space, class Target, class Status, class Derivative>
void add_flux_jacobian_async(mesh::device::MeshView<Space> mesh,
                             mesh::device::AuxConnectivityView<Space> connectivity,
                             Target target, Status& status, Derivative derivative) {
    using Exec = typename Status::execution_space;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using Face = std::remove_cvref_t<decltype(derivative(std::size_t{}))>;
    using Block = typename Face::block_type;
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible);
    mpi::guarded([&] {
        constexpr auto label = "Transport flux Jacobian";
        transport::detail::validate_face_connectivity(mesh, label);
        transport::detail::validate_cell_faces(mesh, connectivity, mesh.sizes.n_own > 0, label);
        assembly::validate_blocks<Exec, Block::rows, Block::cols>(target.blocks);
        assembly::validate_face_entries<Exec>(target.entries, mesh.sizes);
        const auto faces = static_cast<std::size_t>(mesh.sizes.n_faces);
        transport::detail::validate_provider<Exec>(derivative, faces);
        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("transport/add_flux_jacobian", Policy(exec, 0, mesh.sizes.n_own),
            detail::AddFluxJacobian<Space, Target, Derivative, decltype(flags)>{mesh, connectivity, target, derivative, flags});
    });
}

} // namespace krona::transport::balance
