#pragma once

#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/scalar/source/providers.hpp>
#include <krona/transport/scalar/diffusion/plan.hpp>
#include <krona/transport/scalar/diffusion/detail/correction.hpp>

namespace krona::transport::scalar::diffusion::detail {

/// @brief Checks that a correction can read its owned and ghost gradients.
/// @tparam Exec Kokkos execution space that will read the correction data.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam Correction Gradient correction policy, or `NoCorrection`.
/// @param plan Diffusion plan defining the required cell count (`n_cells`).
/// @param correction Correction policy to validate via its `gradients` member or `validate<Exec>()` hook.
template<class Exec, class Real, class Correction>
void validate_correction(const DiffusionPlan<Exec, Real>& plan, const Correction& correction) {
    if constexpr (corrected<Correction>) {
        const auto mesh = plan.mesh_view();
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        if constexpr (requires { correction.gradients; })
            validate_gradients<Exec>(correction.gradients, cells);
        else if constexpr (requires { correction.template validate<Exec>(cells); })
            mpi::guarded([&] { correction.template validate<Exec>(cells); });
    }
}

/// @brief Custom or uniform coefficient providers manage their own validation.
/// @tparam Plan Diffusion plan type.
/// @tparam Coefficient Coefficient provider type.
template<class Plan, class Coefficient> void validate_coefficient(const Plan&, const Coefficient&) {}

/// @brief Checks that a face coefficient view is accessible and covers all local faces.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam View Rank-one coefficient view indexed by local face ID.
/// @param plan Diffusion plan defining `n_faces`.
/// @param c Provider wrapping the face coefficient view.
template<class Exec, class Real, class View>
void validate_coefficient(const DiffusionPlan<Exec, Real>& plan, FaceCoefficient<View> c)
{ scalar::detail::validate_view<Exec>(c.values, static_cast<std::size_t>(plan.mesh_view().sizes.n_faces)); }

/// @brief Rejects `OwnerCellCoefficient` when inner faces exist and checks owned cell extent.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam View Rank-one coefficient view indexed by owned cell ID.
/// @param plan Diffusion plan defining `n_inner_faces` and `n_own`.
/// @param c Exterior-only owner coefficient provider.
template<class Exec, class Real, class View>
void validate_coefficient(const DiffusionPlan<Exec, Real>& plan, OwnerCellCoefficient<View> c) {
    mpi::require(plan.mesh_view().sizes.n_inner_faces == 0,
        "Scalar diffusion: OwnerCellCoefficient is exterior-only; use InterpolatedCellCoefficient for interior faces");
    scalar::detail::validate_view<Exec>(c.values, static_cast<std::size_t>(plan.mesh_view().sizes.n_own));
}

/// @brief Checks that a cell-interpolated coefficient view covers owned and ghost cells.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam View Rank-one coefficient view indexed by local cell ID.
/// @tparam Interpolation Interpolation rule (harmonic or arithmetic).
/// @param plan Diffusion plan defining `n_cells`.
/// @param c Cell coefficient provider to validate.
template<class Exec, class Real, class View, class Interpolation>
void validate_coefficient(const DiffusionPlan<Exec, Real>& plan, InterpolatedCellCoefficient<View, Interpolation> c) {
    scalar::detail::validate_view<Exec>(c.values, static_cast<std::size_t>(plan.mesh_view().sizes.n_cells));
}

/// @brief Checks that the boundary manager borrows the same mesh geometry as the plan.
/// @tparam Exec Kokkos execution space of the diffusion plan.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam Boundary Scalar boundary manager type.
/// @param plan Diffusion plan whose mesh pointers serve as the reference.
/// @param boundary Manager whose face numbering and geometry pointers must match.
template<class Exec, class Real, class Boundary>
void validate_boundary(const DiffusionPlan<Exec, Real>& plan, const Boundary& boundary) {
    const auto m = plan.mesh_view();
    const auto b = boundary.geometry_view();
    const auto& g = m.geometry;
    mpi::require(b.n_cells == m.sizes.n_cells && b.n_inner_faces == m.sizes.n_inner_faces &&
        b.face_owner.data() == m.connectivity.face_owner.data() &&
        b.cell_x.data() == g.cell_centroid_x.data() && b.cell_y.data() == g.cell_centroid_y.data() && b.cell_z.data() == g.cell_centroid_z.data() &&
        b.face_x.data() == g.face_centroid_x.data() && b.face_y.data() == g.face_centroid_y.data() && b.face_z.data() == g.face_centroid_z.data() &&
        b.normal_x.data() == g.face_normal_x.data() && b.normal_y.data() == g.face_normal_y.data() && b.normal_z.data() == g.face_normal_z.data() &&
        b.face_area.data() == g.face_area.data(), "Scalar diffusion: boundary manager must use the same compute mesh");
}

} // namespace krona::transport::scalar::diffusion::detail
