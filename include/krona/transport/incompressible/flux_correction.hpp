#pragma once

#include <krona/boundary/geometry_view.hpp>
#include <krona/boundary/patches.hpp>
#include <krona/transport/incompressible/pressure_diffusivity.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/status.hpp>

#include <cmath>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Applies the discrete Poisson flux correction on interior and MPI-interface faces.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type matching the Poisson solve.
/// @tparam FluxStarView Readable rank-one predicted face mass flow rate view (`m_f^*`).
/// @tparam FluxOutView Writable rank-one corrected face mass flow rate view (may alias `FluxStarView`).
/// @tparam PressureCorrView Readable rank-one solved pressure correction view `p'^{(k+1)}` (`extent >= n_cells`).
/// @tparam Diffusivity Coefficient provider matching the Poisson `DiffusionOperator`.
/// @tparam Correction Gradient correction policy holding the frozen `grad(p')^{(k)}` from the last RHS assembly.
/// @tparam ScalarFlags Writable device flags containing `transport::scalar::DiagnosticGroup`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class FluxStarView, class FluxOutView,
         class PressureCorrView, class Diffusivity, class Correction, class ScalarFlags, class Flags>
struct CorrectInnerFluxKernel {
    scalar::diffusion::StencilData<Space> stencil;  ///< Borrowed mesh geometry and optional cached metrics.
    LocalIndex n_own;                               ///< Number of owned cells on this rank.
    LocalIndex n_cells;                             ///< Number of real cells (owned plus MPI ghosts).
    FluxStarView mass_flux_star;                    ///< Predicted face mass flow rates `m_f^*`.
    FluxOutView mass_flux_out;                      ///< Corrected face mass flow rates `m_f`.
    PressureCorrView p_prime;                       ///< Solved pressure correction `p'^{(k+1)}` with current ghosts.
    transport::IsotropicDiffusion<Diffusivity> law; ///< Diffusion law matching the Poisson solve.
    Correction correction;                          ///< Frozen gradient correction matching the last Poisson RHS.
    ScalarFlags scalar_flags;                       ///< Scalar diffusion diagnostics passed to `interior_flux`.
    Flags flags;                                    ///< Incompressible diagnostics for the open assembly batch.
    Real time;                                      ///< Physical evaluation time passed to face providers.

    /// @brief Adds `a_f * (p'_O - p'_N) + c_f^{(k)}` to `m_f^*` for one interior or interface face.
    /// @param face Local index in `[0, n_inner_faces)`.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const std::size_t f = static_cast<std::size_t>(face);
        const LocalIndex owner = stencil.face_owner(f);
        const LocalIndex neighbour = stencil.face_neigh(f);
        if (owner < 0 || owner >= n_own || neighbour < 0 || neighbour >= n_cells) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const Real m_star = static_cast<Real>(mass_flux_star(f));
        const Real p_o = static_cast<Real>(p_prime(static_cast<std::size_t>(owner)));
        const Real p_n = static_cast<Real>(p_prime(static_cast<std::size_t>(neighbour)));
        if (!Kokkos::isfinite(m_star) || !Kokkos::isfinite(p_o) || !Kokkos::isfinite(p_n)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const auto flux = scalar::diffusion::interior_flux<Real>(stencil, face, law, correction, scalar_flags, time);
        if (!(flux.conductance > Real{0})) return;
        store_checked(mass_flux_out, f, m_star + flux.conductance * (p_o - p_n) + flux.constant, flags);
    }
};

/// @brief Applies the discrete Poisson flux correction on one boundary patch.
/// @tparam Space Memory space of the borrowed mesh geometry views.
/// @tparam Real Floating-point arithmetic type matching the Poisson solve.
/// @tparam Condition Concrete scalar boundary condition on the active patch.
/// @tparam FluxStarView Readable rank-one predicted face mass flow rate view (`m_f^*`).
/// @tparam FluxOutView Writable rank-one corrected face mass flow rate view (may alias `FluxStarView`).
/// @tparam PressureCorrView Readable rank-one solved pressure correction view `p'^{(k+1)}`.
/// @tparam Diffusivity Coefficient provider matching the Poisson `DiffusionOperator`.
/// @tparam Correction Frozen gradient correction matching the last Poisson RHS.
/// @tparam ScalarFlags Writable device flags containing `transport::scalar::DiagnosticGroup`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class Condition, class FluxStarView, class FluxOutView,
         class PressureCorrView, class Diffusivity, class Correction, class ScalarFlags, class Flags>
struct CorrectBoundaryFluxKernel {
    boundary::GeometryView<Space> geometry;         ///< Borrowed mesh geometry used to build boundary contexts.
    LocalIndex n_own;                               ///< Number of owned cells on this rank.
    Condition condition;                            ///< Scalar boundary condition assigned to the active patch.
    FluxStarView mass_flux_star;                    ///< Predicted face mass flow rates `m_f^*`.
    FluxOutView mass_flux_out;                      ///< Corrected face mass flow rates `m_f`.
    PressureCorrView p_prime;                       ///< Solved pressure correction `p'^{(k+1)}`.
    transport::IsotropicDiffusion<Diffusivity> law; ///< Diffusion law matching the Poisson solve.
    Correction correction;                          ///< Frozen gradient correction matching the last Poisson RHS.
    ScalarFlags scalar_flags;                       ///< Scalar diffusion diagnostics passed to `boundary_flux`.
    Flags flags;                                    ///< Incompressible diagnostics for the open assembly batch.
    Real time;                                      ///< Physical evaluation time passed to face providers.

    /// @brief Adds `a_b * p'_O + c_b^{(k)}` to `m_f^*` (zero on `NormalGradient{0}` patches).
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        if (c.owner < 0 || c.owner >= n_own ||
            !Kokkos::isfinite(c.distance) || !(c.distance > Real{0})) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        const std::size_t f = static_cast<std::size_t>(face);
        const Real m_star = static_cast<Real>(mass_flux_star(f));
        const Real p_o = static_cast<Real>(p_prime(static_cast<std::size_t>(c.owner)));
        if (!Kokkos::isfinite(m_star) || !Kokkos::isfinite(p_o)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const auto flux = scalar::diffusion::boundary_flux(c, condition, law, correction, scalar_flags);
        store_checked(mass_flux_out, f, m_star + flux.owner * p_o + flux.constant, flags);
    }
};

} // namespace detail

/// @brief Corrects face mass flow rates using solved `p'^{(k+1)}` and the frozen correction from the last Poisson RHS.
/// @tparam Real Floating-point arithmetic type matching the Poisson `DiffusionOperator`.
/// @tparam Space Kokkos memory space of the borrowed mesh and optional metric cache.
/// @tparam PressureView `PressureProjectionView` (for `p'`) or `boundary::scalar::Manager` matching `mesh`.
/// @tparam FluxStarView Readable rank-one predicted face mass flow rate view (`m_f^*`, `extent >= n_faces`).
/// @tparam FluxOutView Writable rank-one output view (`extent >= n_faces`; may alias `FluxStarView`).
/// @tparam PressureCorrView Readable rank-one `p'^{(k+1)}` view (`extent >= n_cells`, ghosts MUST be current).
/// @tparam Diffusivity Coefficient provider matching the Poisson `DiffusionOperator` (e.g. `PressureDiffusivity`).
/// @tparam Status Diagnostic status registering `transport::scalar::DiagnosticGroup` and `DiagnosticGroup`.
/// @tparam Correction Gradient correction policy matching the frozen `grad(p')^{(k)}` of the last Poisson solve.
/// @param mesh Borrowed device mesh with `faces_grouped == true`, `FaceCells`, `CellGeometry`, and `FaceGeometry`.
/// @param aux_geometry Optional cached diffusion metrics matching the Poisson solve.
/// @param pressure_view Pressure-correction boundary view (`PressureOutlet -> FixedValue{0}`, others `NormalGradient{0}`).
/// @param mass_flux_star Predicted face mass flow rates `m_f^*`.
/// @param mass_flux_out Output corrected face mass flow rates `m_f` (in-place aliasing with `mass_flux_star` is supported).
/// @param p_prime Solved pressure correction `p'^{(k+1)}` after MPI halo exchange.
/// @param diffusivity Positive diffusivity coefficient provider matching the Poisson matrix (`Gamma_f = rho_f * d_bar_f`).
/// @param status Open diagnostic batch registering scalar and incompressible diagnostic groups.
/// @param correction Frozen gradient correction matching the last Poisson RHS assembly (before overwriting `grad(p')`).
/// @param time Physical evaluation time passed to face and boundary providers.
/// @details Call strictly AFTER halo-exchanging `p'^{(k+1)}` and BEFORE overwriting the frozen `grad(p')^{(k)}`
/// used in the last Poisson RHS assembly. Applies `m_f = m_f^* + a_f * (p'_O - p'_N) + c_f^{(k)}` on inner faces
/// and `m_f = m_f^* + a_b * p'_O + c_b^{(k)}` on boundary faces (zero on Neumann patches). Note: `boundary_flux`
/// sets `scalar::detail::HasAnchor` on Dirichlet outlets; open a fresh diagnostic batch before the next Poisson assembly.
template<class Real = ComputeReal, class Space, class PressureView,
         class FluxStarView, class FluxOutView, class PressureCorrView,
         class Diffusivity, class Status,
         class Correction = numerics::gradient::NoCorrection>
void correct_face_fluxes_async(mesh::device::MeshView<Space> mesh,
                               mesh::device::AuxGeometryView<Space> aux_geometry,
                               const PressureView& pressure_view,
                               FluxStarView mass_flux_star, FluxOutView mass_flux_out,
                               PressureCorrView p_prime, Diffusivity diffusivity,
                               Status& status, Correction correction = {},
                               std::type_identity_t<Real> time = Real{0}) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using ScalarFlags = diagnostics::DeviceFlags<scalar::DiagnosticGroup>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;
    using CondReal = detail::scalar_boundary_real_t<PressureView>;

    static_assert(std::is_floating_point_v<Real>);
    static_assert(std::is_same_v<Real, CondReal>,
                  "Incompressible continuity: Real must match the pressure boundary view's scalar type");
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible continuity: mesh memory space is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(std::isfinite(time), "Incompressible continuity: time must be finite");
        detail::validate_face_mesh(mesh, "Incompressible continuity");
        detail::validate_boundary_mesh(mesh, pressure_view, "Incompressible continuity");

        const auto faces = static_cast<std::size_t>(mesh.sizes.n_faces);
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        transport::detail::validate_view<Exec>(mass_flux_star, faces);
        transport::detail::validate_output<Exec>(mass_flux_out, faces);
        transport::detail::validate_view<Exec>(p_prime, cells);
        detail::validate_face_coefficient<Exec>(mesh, diffusivity);
        detail::validate_correction_data<Exec>(correction, cells);

        const auto& exec = status.execution_space_instance();
        mpi::require(pressure_view.execution_space() == exec,
                     "Incompressible continuity: pressure boundary view execution instance mismatch");
        if (mesh.sizes.n_faces == 0) return;

        const auto scalar_flags = status.template device_flags<scalar::DiagnosticGroup>(exec);
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        const auto law = transport::IsotropicDiffusion<Diffusivity>{diffusivity};
        const scalar::diffusion::StencilData<Space> stencil(mesh, {}, aux_geometry);
        if (mesh.sizes.n_inner_faces > 0) {
            Kokkos::parallel_for("incompressible/correct_inner_fluxes",
                Range(exec, 0, mesh.sizes.n_inner_faces),
                detail::CorrectInnerFluxKernel<Space, Real, FluxStarView, FluxOutView,
                                               PressureCorrView, Diffusivity, Correction, ScalarFlags, Flags>{
                    stencil, mesh.sizes.n_own, mesh.sizes.n_cells,
                    mass_flux_star, mass_flux_out, p_prime, law, correction, scalar_flags, flags, time});
        }
        pressure_view.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/correct_boundary_fluxes",
                Range(exec, range.begin, range.end),
                detail::CorrectBoundaryFluxKernel<Space, Real, C, FluxStarView, FluxOutView,
                                                  PressureCorrView, Diffusivity, Correction, ScalarFlags, Flags>{
                    pressure_view.geometry_view(), mesh.sizes.n_own, condition,
                    mass_flux_star, mass_flux_out, p_prime, law, correction, scalar_flags, flags, time});
        });
    });
}

} // namespace krona::transport::incompressible
