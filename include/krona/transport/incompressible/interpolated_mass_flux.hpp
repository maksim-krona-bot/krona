#pragma once

#include <krona/boundary/patches.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/transport/incompressible/detail/mass_flux.hpp>
#include <krona/transport/scalar/diffusion/stencil_data.hpp>

#include <cmath>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Initializes interior/interface face mass fluxes from interpolated cell velocity.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type.
/// @tparam FluxOut Writable rank-one face mass flow rate view.
/// @tparam Ux Readable rank-one x-velocity view (`extent >= n_cells`).
/// @tparam Uy Readable rank-one y-velocity view (`extent >= n_cells`).
/// @tparam Uz Readable rank-one z-velocity view (`extent >= n_cells`).
/// @tparam Density Positive face density provider.
/// @tparam Flags Writable device flags for `DiagnosticGroup`.
template<class Space, class Real, class FluxOut, class Ux, class Uy, class Uz, class Density, class Flags>
struct InterpolatedInnerMassFluxKernel {
    transport::scalar::diffusion::StencilData<Space> stencil; ///< Mesh geometry and optional cached metrics.
    LocalIndex n_own;                                         ///< Number of owned cells on this rank.
    LocalIndex n_cells;                                       ///< Total real cells (owned plus MPI ghosts).
    FluxOut mass_flux;                                        ///< Output signed face mass flow rate view.
    Ux u_x;                                                   ///< Cell x-velocity with current ghosts.
    Uy u_y;                                                   ///< Cell y-velocity with current ghosts.
    Uz u_z;                                                   ///< Cell z-velocity with current ghosts.
    Density density;                                          ///< Positive face density provider.
    Flags flags;                                              ///< Batch diagnostics.
    Real time;                                                ///< Evaluation time.

    /// @brief Computes `rho * A_f * dot(u_bar_f, n_f)` for one interior or interface face.
    /// @param face Local face index in `[0, n_inner_faces)`.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto metrics = stencil.template interior<Real, false>(face, time);
        const auto& c = metrics.context;
        if (c.owner < 0 || c.owner >= n_own || c.neighbour < 0 || c.neighbour >= n_cells ||
            !Kokkos::isfinite(c.owner_weight) || !(c.owner_weight >= Real{0} && c.owner_weight <= Real{1}) ||
            !Kokkos::isfinite(c.area) || c.area < Real{0}) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const std::size_t o = static_cast<std::size_t>(c.owner);
        const std::size_t nb = static_cast<std::size_t>(c.neighbour);
        const auto u_bar = interpolate_velocity<Real>(u_x, u_y, u_z, o, nb, c.owner_weight);
        const Real rho = static_cast<Real>(density(c));
        if (!Kokkos::isfinite(rho) || !(rho > Real{0}) || !math::isfinite(u_bar)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const math::Vector3<Real> n{c.nx, c.ny, c.nz};
        store_checked(mass_flux, static_cast<std::size_t>(face), rho * c.area * u_bar.dot(n), flags);
    }
};

/// @brief Initializes boundary face mass fluxes on one physical patch.
/// @tparam Space Memory space of the borrowed boundary geometry.
/// @tparam Real Floating-point arithmetic type.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical condition stored on the active patch.
/// @tparam FluxOut Writable rank-one face mass flow rate view.
/// @tparam Ux Readable rank-one x-velocity view (`extent >= n_own`).
/// @tparam Uy Readable rank-one y-velocity view (`extent >= n_own`).
/// @tparam Uz Readable rank-one z-velocity view (`extent >= n_own`).
/// @tparam Density Positive face density provider.
/// @tparam Flags Writable device flags for `DiagnosticGroup`.
template<class Space, class Real, class CondReal, class Condition,
         class FluxOut, class Ux, class Uy, class Uz, class Density, class Flags>
struct BoundaryMassFluxKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh boundary geometry.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    Condition condition;                    ///< Physical boundary condition for the active patch.
    FluxOut mass_flux;                      ///< Output signed face mass flow rate view.
    Ux u_x;                                 ///< Cell x-velocity.
    Uy u_y;                                 ///< Cell y-velocity.
    Uz u_z;                                 ///< Cell z-velocity.
    Density density;                        ///< Positive face density provider.
    Flags flags;                            ///< Batch diagnostics.
    Real time;                              ///< Evaluation time passed to profile providers.

    /// @brief Computes the outward boundary mass flow rate on one face.
    /// @param face Local boundary face index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if (c.owner < 0 || c.owner >= n_own || !Kokkos::isfinite(c.area) || c.area < Real{0}) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        if constexpr (!is_incompressible_condition<Numeric, CondReal>) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }

        const Real rho = static_cast<Real>(density(c));
        if (!Kokkos::isfinite(rho) || !(rho > Real{0})) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const auto f = static_cast<std::size_t>(face);
        if constexpr (is_neumann_pressure_condition<Numeric, CondReal>) {
            store_prescribed_boundary_mass_flux(mass_flux, f, numeric, c, rho, flags);
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<CondReal>>) {
            const auto normal = boundary::physical::normal(c);
            const std::size_t o = static_cast<std::size_t>(c.owner);
            const math::Vector3<Real> u_o{
                static_cast<Real>(u_x(o)), static_cast<Real>(u_y(o)), static_cast<Real>(u_z(o))};
            if (!math::isfinite(u_o)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const Real u_n = u_o.dot(normal);
            if (u_n < Real{0}) {
                math::Vector3<Real> u_back{};
                if (!try_outlet_backflow_velocity(condition, c, u_n, u_back)) {
                    flags.set(AssemblyFlag::BadBackflow);
                    return;
                }
                store_checked(mass_flux, f, rho * c.area * u_back.dot(normal), flags);
            } else {
                store_checked(mass_flux, f, rho * c.area * u_n, flags);
            }
        }
    }
};

} // namespace detail

/// @brief Computes face mass fluxes from interpolated velocity and physical boundary conditions.
/// @tparam Real Arithmetic type for the face calculations.
/// @tparam Space Memory space of the borrowed mesh views.
/// @tparam Boundary Finalized physical boundary manager for the mesh.
/// @tparam FluxOut Writable rank-one face flux view.
/// @tparam Ux Readable rank-one x-velocity view.
/// @tparam Uy Readable rank-one y-velocity view.
/// @tparam Uz Readable rank-one z-velocity view.
/// @tparam Status Open diagnostic batch registering `DiagnosticGroup`.
/// @tparam Density Scalar value or provider callable on inner and boundary face contexts.
/// @param mesh Mesh view with grouped faces and attached connectivity and geometry.
/// @param geometry Optional cached face metrics on the same mesh.
/// @param boundary Physical boundary manager used to evaluate the outer faces.
/// @param mass_flux Output signed mass flux for every local face.
/// @param u_x,u_y,u_z Current velocity, including already synchronized MPI ghosts.
/// @param density Positive constant or the same face density provider used by Rhie-Chow.
/// @param status Diagnostic batch on the same execution instance as the boundary manager.
/// @param time Evaluation time for boundary profiles.
template<class Real, class Space, class Boundary, class FluxOut, class Ux, class Uy, class Uz,
         class Status, class Density = Real>
void compute_interpolated_mass_flux_async(
    mesh::device::MeshView<Space> mesh, mesh::device::AuxGeometryView<Space> geometry,
    const Boundary& boundary, FluxOut mass_flux, Ux u_x, Uy u_y, Uz u_z,
    Density density, Status& status, Real time) {
    using Exec = typename Status::execution_space;
    using CondReal = detail::boundary_real_t<Boundary>;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    static_assert(std::is_same_v<Real, CondReal>);

    mpi::guarded([&] {
        const auto& exec = status.execution_space_instance();
        mpi::require(boundary.execution_space() == exec,
                     "Incompressible mass flux: boundary execution instance mismatch");
        mpi::require(std::isfinite(time), "Incompressible mass flux: time must be finite");
        detail::validate_face_mesh(mesh, "Incompressible mass flux");
        detail::validate_boundary_mesh(mesh, boundary, "Incompressible mass flux");
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        transport::detail::validate_view<Exec>(u_x, cells);
        transport::detail::validate_view<Exec>(u_y, cells);
        transport::detail::validate_view<Exec>(u_z, cells);
        transport::detail::validate_output<Exec>(mass_flux, static_cast<std::size_t>(mesh.sizes.n_faces));
        const auto provider = [&] {
            if constexpr (std::is_arithmetic_v<Density>) {
                const Real rho = static_cast<Real>(density);
                mpi::require(std::isfinite(rho) && rho > Real{0},
                             "Incompressible mass flux: density must be finite and positive");
                return UniformCoefficient<Real>{rho};
            } else {
                detail::validate_face_coefficient<Exec>(mesh, density);
                return density;
            }
        }();
        using Provider = std::remove_cvref_t<decltype(provider)>;

        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        const scalar::diffusion::StencilData<Space> stencil(mesh, {}, geometry);
        if (mesh.sizes.n_inner_faces > 0) {
            Kokkos::parallel_for("incompressible/interpolated_inner_mass_flux",
                Policy(exec, 0, mesh.sizes.n_inner_faces),
                detail::InterpolatedInnerMassFluxKernel<Space, Real, FluxOut, Ux, Uy, Uz, Provider,
                                                        decltype(flags)>{
                    stencil, mesh.sizes.n_own, mesh.sizes.n_cells, mass_flux, u_x, u_y, u_z, provider, flags, time});
        }
        boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/boundary_mass_flux", Policy(exec, range.begin, range.end),
                detail::BoundaryMassFluxKernel<Space, Real, CondReal, C, FluxOut, Ux, Uy, Uz, Provider,
                                               decltype(flags)>{
                    boundary.geometry_view(), mesh.sizes.n_own, condition, mass_flux, u_x, u_y, u_z,
                    provider, flags, time});
        });
    });
}

} // namespace krona::transport::incompressible
