#pragma once

#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/math/vector3.hpp>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Adds `V_P * body_force(cell)` to the three delta-form momentum residuals.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Volumes Readable rank-one cell volume view.
/// @tparam Rx Writable rank-one x-momentum residual view.
/// @tparam Ry Writable rank-one y-momentum residual view.
/// @tparam Rz Writable rank-one z-momentum residual view.
/// @tparam Source Device-callable returning `math::Vector3<...>` body force per unit volume.
/// @tparam Flags Writable device flags for `DiagnosticGroup`.
template<class Real, class Volumes, class Rx, class Ry, class Rz, class Source, class Flags>
struct AddMomentumBodyForceKernel {
    Volumes volumes; ///< Owned cell volumes.
    Rx r_x;          ///< x-momentum residual view.
    Ry r_y;          ///< y-momentum residual view.
    Rz r_z;          ///< z-momentum residual view.
    Source source;   ///< Volumetric momentum source provider `f(cell)`.
    Flags flags;     ///< Batch diagnostics.

    /// @brief Increments all three component residuals for owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Value = typename Rx::non_const_value_type;
        const Real vol = static_cast<Real>(volumes(i));
        const auto f = math::cast<Real>(source(i));
        if (!Kokkos::isfinite(vol) || !(vol > Real{0}) || !math::isfinite(f)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const Value nx = r_x(i) + static_cast<Value>(vol * f.x);
        const Value ny = r_y(i) + static_cast<Value>(vol * f.y);
        const Value nz = r_z(i) + static_cast<Value>(vol * f.z);
        if (!Kokkos::isfinite(nx) || !Kokkos::isfinite(ny) || !Kokkos::isfinite(nz)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        r_x(i) = nx;
        r_y(i) = ny;
        r_z(i) = nz;
    }
};

} // namespace detail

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
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

    mpi::guarded([&] {
        mpi::require(mesh.sizes.n_own >= 0 && mesh.has(mesh::device::MeshData::CellGeometry),
                     "Incompressible momentum source: attach cell geometry");
        const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
        const auto& volumes = mesh.geometry.cell_volume;
        mpi::require(volumes.extent(0) >= owned, "Incompressible momentum source: missing cell volumes");
        scalar::detail::validate_output<Exec>(r_x, owned);
        scalar::detail::validate_output<Exec>(r_y, owned);
        scalar::detail::validate_output<Exec>(r_z, owned);
        if (owned == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/add_momentum_body_force", Policy(exec, 0, owned),
            detail::AddMomentumBodyForceKernel<Real, decltype(mesh.geometry.cell_volume), Rx, Ry, Rz,
                                               Source, decltype(flags)>{
                volumes, r_x, r_y, r_z, body_force, flags});
    });
}

} // namespace krona::transport::incompressible
