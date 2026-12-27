#pragma once

#include <krona/mesh/device/mesh_view.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/scalar/detail/views.hpp>

namespace krona::transport::scalar::diffusion {

/// @brief Invokes the optional host storage check of a custom face provider.
/// @tparam Exec Execution space that will read the face data.
/// @tparam Space Memory space of the borrowed mesh.
/// @tparam Coefficient Provider optionally exposing validate<Exec>(mesh).
/// @param mesh Mesh defining the accessible face and cell ranges.
/// @param c Provider whose data must be valid on those ranges.
template<class Exec, class Space, class Coefficient>
void validate_face_coefficient(const mesh::device::MeshView<Space>& mesh, const Coefficient& c) {
    if constexpr (requires { c.template validate<Exec>(mesh); })
        mpi::guarded([&] { c.template validate<Exec>(mesh); });
}

/// @brief Checks that a face coefficient view is accessible and covers all local faces.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Space Memory space of the borrowed mesh.
/// @tparam View Rank-one coefficient view indexed by local face ID.
/// @param mesh Device mesh defining `n_faces`.
/// @param c Provider wrapping the face coefficient view.
template<class Exec, class Space, class View>
void validate_face_coefficient(const mesh::device::MeshView<Space>& mesh, FaceCoefficient<View> c)
{ scalar::detail::validate_view<Exec>(c.values, static_cast<std::size_t>(mesh.sizes.n_faces)); }

/// @brief Rejects `OwnerCellCoefficient` when inner faces exist and checks owned cell extent.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Space Memory space of the borrowed mesh.
/// @tparam View Rank-one coefficient view indexed by owned cell ID.
/// @param mesh Device mesh defining `n_inner_faces` and `n_own`.
/// @param c Exterior-only owner coefficient provider.
template<class Exec, class Space, class View>
void validate_face_coefficient(const mesh::device::MeshView<Space>& mesh, OwnerCellCoefficient<View> c) {
    mpi::require(mesh.sizes.n_inner_faces == 0,
        "Scalar diffusion: OwnerCellCoefficient is exterior-only; use InterpolatedCellCoefficient for interior faces");
    scalar::detail::validate_view<Exec>(c.values, static_cast<std::size_t>(mesh.sizes.n_own));
}

/// @brief Checks that a cell-interpolated coefficient view covers owned and ghost cells.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Space Memory space of the borrowed mesh.
/// @tparam View Rank-one coefficient view indexed by local cell ID.
/// @tparam Interpolation Interpolation rule (harmonic or arithmetic).
/// @param mesh Device mesh defining `n_cells`.
/// @param c Cell coefficient provider to validate.
template<class Exec, class Space, class View, class Interpolation>
void validate_face_coefficient(const mesh::device::MeshView<Space>& mesh, InterpolatedCellCoefficient<View, Interpolation> c) {
    scalar::detail::validate_view<Exec>(c.values, static_cast<std::size_t>(mesh.sizes.n_cells));
}

} // namespace krona::transport::scalar::diffusion
