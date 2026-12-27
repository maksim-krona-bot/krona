#pragma once

#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/diffusion/validate_coefficient.hpp>
#include <krona/transport/balance/providers.hpp>
#include <krona/transport/scalar/diffusion/plan.hpp>
#include <krona/transport/detail/correction.hpp>
#include <krona/numerics/gradient/validation.hpp>

namespace krona::transport::scalar::diffusion::detail {

/// @brief Checks that a correction can read its owned and ghost gradients.
/// @tparam Exec Kokkos execution space that will read the correction data.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam Correction Gradient correction policy, or `NoCorrection`.
/// @param plan Diffusion plan defining the required cell count (`n_cells`).
/// @param correction Correction policy to validate via its `gradients` member or `validate<Exec>()` hook.
template<class Exec, class Real, class Correction>
void validate_correction(const DiffusionPlan<Exec, Real>& plan, const Correction& correction) {
    numerics::gradient::validate_correction_data<Exec>(correction, static_cast<std::size_t>(plan.mesh_view().sizes.n_cells));
}

/// @brief Validates the coefficient against all cells and faces of the plan.
/// @tparam Exec Execution space that reads the coefficient.
/// @tparam Real Arithmetic type of the plan.
/// @tparam Coefficient Built-in or custom face provider.
/// @param plan Diffusion plan defining local storage requirements.
/// @param coefficient Provider to validate.
template<class Exec, class Real, class Coefficient>
void validate_coefficient(const DiffusionPlan<Exec, Real>& plan, const Coefficient& coefficient) {
    validate_face_coefficient<Exec>(plan.mesh_view(), coefficient);
}

/// @brief Checks that the boundary manager borrows the same mesh geometry as the plan.
/// @tparam Exec Kokkos execution space of the diffusion plan.
/// @tparam Real Arithmetic type of the diffusion plan.
/// @tparam Boundary Scalar boundary manager type.
/// @param plan Diffusion plan whose mesh pointers serve as the reference.
/// @param boundary Manager whose face numbering and geometry pointers must match.
template<class Exec, class Real, class Boundary>
void validate_boundary(const DiffusionPlan<Exec, Real>& plan, const Boundary& boundary) {
    transport::detail::validate_boundary_mesh(plan.mesh_view(), boundary,
        "Scalar diffusion: boundary manager must use the same compute mesh");
}

} // namespace krona::transport::scalar::diffusion::detail
