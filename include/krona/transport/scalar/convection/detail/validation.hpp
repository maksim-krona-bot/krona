#pragma once

#include <krona/transport/scalar/convection/plan.hpp>
#include <krona/transport/scalar/convection/reconstruction.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/detail/views.hpp>

#include <cmath>
#include <type_traits>

namespace krona::transport::scalar::convection::detail {

/// @brief Custom mass flux providers manage their own input checks.
/// @tparam Exec Execution space that will read the provider.
/// @tparam Flux Callable providing the signed mass rate.
template<class Exec, class Flux>
void validate_flux(const Flux&, std::size_t) {}

/// @brief Checks that a stored flux supplies an entry for each local face.
/// @tparam Exec Execution space that will read the flux array.
/// @tparam View Type of the mass flux array.
/// @param flux Provider wrapping the array.
/// @param faces Number of faces in the complete local mesh.
template<class Exec, class View>
void validate_flux(const FaceMassFlux<View>& flux, std::size_t faces) {
    transport::detail::validate_view<Exec>(flux.values, faces);
}

/// @brief Checks that the boundary manager borrows the geometry from this compute mesh.
/// @tparam Mesh Type of the plan's device mesh view.
/// @tparam Boundary Scalar manager that will supply the patch conditions.
/// @param mesh Device mesh from the convection plan.
/// @param boundary Manager whose face numbering and view storage must match.
template<class Mesh, class Boundary>
void validate_boundary(const Mesh& mesh, const Boundary& boundary) {
    transport::detail::validate_boundary_mesh(mesh, boundary,
        "Scalar convection: boundary manager must use the same compute mesh");
}

/// @brief Rejects an invalid evaluation time before handing it to the providers.
/// @tparam Real Arithmetic type used by the operator.
/// @param time Time at which the face terms are evaluated.
template<class Real>
void validate_time(Real time) {
    mpi::require(std::isfinite(time), "Scalar convection: time must be finite");
}

/// @brief Checks the fields borrowed by the built-in providers.
/// @tparam Exec Execution space that will read the provider inputs.
/// @tparam Real Floating-point type used to evaluate face fluxes.
/// @tparam Flux Callable providing the signed mass rate.
/// @tparam Reconstruction Policy providing face trace increments.
/// @param plan Convection plan defining the required input sizes.
/// @param flux Mass rate provider for this launch.
/// @param reconstruction Reconstruction policy for this launch.
/// @param with_boundary Whether to include the boundary formula in the reconstruction checks.
/// @param use_reconstruction Whether the launch reads reconstruction inputs.
template<class Exec, class Real, class Flux, class Reconstruction>
void validate_providers(const ConvectionPlan<Exec, Real>& plan, const Flux& flux, const Reconstruction& reconstruction,
                        bool with_boundary, bool use_reconstruction = true) {
    static_assert(!std::is_arithmetic_v<Reconstruction>, "Pass time after reconstruction and inflow policies");
    const auto sizes = plan.mesh_view().sizes;
    validate_flux<Exec>(flux, static_cast<std::size_t>(sizes.n_faces));
    if (use_reconstruction)
        validate_reconstruction<Exec>(reconstruction, static_cast<std::size_t>(sizes.n_cells), with_boundary);
}

} // namespace krona::transport::scalar::convection::detail
