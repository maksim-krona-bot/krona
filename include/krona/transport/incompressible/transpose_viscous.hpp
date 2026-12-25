#pragma once

#include <krona/math/vector3.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/viscous/constitutive.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/scalar/detail/views.hpp>
#include <krona/transport/scalar/diffusion/stencil_data.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Zero-overhead policy tag that skips the explicit transpose/dilatation viscous term.
struct NoTransposeViscous {};

/// @brief Policy tag enabling the explicit transpose/dilatation viscous term `div(tau - mu * grad(u))`.
struct TransposeViscous {};

namespace detail {

/// @brief Reads a 3-component gradient vector into `math::Vector3<Real>`.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Vector Vector-like type supporting `operator[]` for indices `0`, `1`, and `2`.
/// @param v Source gradient vector.
/// @return Converted `math::Vector3<Real>`.
template<class Real, class Vector>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> read_gradient3(const Vector& v) {
    return {static_cast<Real>(v[0]), static_cast<Real>(v[1]), static_cast<Real>(v[2])};
}

/// @brief Evaluates and accumulates `A_f * (tau - mu * grad(u)) * n_f` across local faces.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type used for face interpolation and stress evaluation.
/// @tparam RhsX Writable rank-one owned-cell RHS/residual view for x-momentum.
/// @tparam RhsY Writable rank-one owned-cell RHS/residual view for y-momentum.
/// @tparam RhsZ Writable rank-one owned-cell RHS/residual view for z-momentum.
/// @tparam GradU Device-callable cell gradient reader for u-velocity.
/// @tparam GradV Device-callable cell gradient reader for v-velocity.
/// @tparam GradW Device-callable cell gradient reader for w-velocity.
/// @tparam Viscosity Device-callable returning dynamic shear viscosity `mu >= 0` for a face context.
/// @tparam BulkViscosity Device-callable returning bulk viscosity `zeta >= 0` for a face context.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class RhsX, class RhsY, class RhsZ,
         class GradU, class GradV, class GradW, class Viscosity, class BulkViscosity, class Flags>
struct TransposeViscousKernel {
    scalar::diffusion::StencilData<Space> stencil; ///< Borrowed mesh geometry and optional cached metrics.
    LocalIndex n_own;                              ///< Number of owned cells updated on this rank.
    LocalIndex n_cells;                            ///< Number of real cells (owned plus MPI ghosts).
    LocalIndex n_inner_faces;                      ///< Count of interior and MPI-interface faces `[0, n_inner_faces)`.
    RhsX rhs_x;                                    ///< Owned-cell RHS or residual for x-momentum.
    RhsY rhs_y;                                    ///< Owned-cell RHS or residual for y-momentum.
    RhsZ rhs_z;                                    ///< Owned-cell RHS or residual for z-momentum.
    GradU grad_u;                                  ///< Cell gradient reader for u-velocity.
    GradV grad_v;                                  ///< Cell gradient reader for v-velocity.
    GradW grad_w;                                  ///< Cell gradient reader for w-velocity.
    Viscosity viscosity;                           ///< Dynamic shear viscosity provider `mu >= 0`.
    BulkViscosity bulk_viscosity;                  ///< Bulk viscosity provider `zeta >= 0`.
    Flags flags;                                   ///< Diagnostics for the open assembly batch.
    Real time;                                     ///< Physical evaluation time passed to providers.

    /// @brief Adds `+A_f * tau_rem * n_f` to owner and `-A_f * tau_rem * n_f` to an owned neighbour.
    /// @param face Local face index across interior, MPI-interface, and boundary faces.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const bool is_inner = face < n_inner_faces;
        scalar::diffusion::InteriorFaceContext<Real> c{};
        math::Vector3<Real> gu{};
        math::Vector3<Real> gv{};
        math::Vector3<Real> gw{};

        if (is_inner) {
            const auto metrics = stencil.template interior<Real, false>(face, time);
            c = metrics.context;
            if (c.owner < 0 || c.owner >= n_own || c.neighbour < 0 || c.neighbour >= n_cells ||
                !Kokkos::isfinite(c.owner_weight) || !(c.owner_weight >= Real{0} && c.owner_weight <= Real{1})) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const std::size_t o = static_cast<std::size_t>(c.owner);
            const std::size_t n = static_cast<std::size_t>(c.neighbour);
            const Real w_o = c.owner_weight;
            const Real w_n = Real{1} - w_o;
            gu = read_gradient3<Real>(grad_u(o)) * w_o + read_gradient3<Real>(grad_u(n)) * w_n;
            gv = read_gradient3<Real>(grad_v(o)) * w_o + read_gradient3<Real>(grad_v(n)) * w_n;
            gw = read_gradient3<Real>(grad_w(o)) * w_o + read_gradient3<Real>(grad_w(n)) * w_n;
        } else {
            const std::size_t f = static_cast<std::size_t>(face);
            const LocalIndex owner = stencil.face_owner(f);
            if (owner < 0 || owner >= n_own) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const std::size_t o = static_cast<std::size_t>(owner);
            const math::Vector3<Real> n{static_cast<Real>(stencil.normal_x(f)),
                                        static_cast<Real>(stencil.normal_y(f)),
                                        static_cast<Real>(stencil.normal_z(f))};
            const math::Vector3<Real> fc{static_cast<Real>(stencil.face_x(f)),
                                         static_cast<Real>(stencil.face_y(f)),
                                         static_cast<Real>(stencil.face_z(f))};
            const math::Vector3<Real> cc{static_cast<Real>(stencil.cell_x(o)),
                                         static_cast<Real>(stencil.cell_y(o)),
                                         static_cast<Real>(stencil.cell_z(o))};
            c = {face, owner, LocalIndex{-1}, fc.x, fc.y, fc.z, n.x, n.y, n.z,
                 (fc - cc).dot(n), static_cast<Real>(stencil.area(f)), time, Real{1}};
            gu = read_gradient3<Real>(grad_u(o));
            gv = read_gradient3<Real>(grad_v(o));
            gw = read_gradient3<Real>(grad_w(o));
        }

        if (!Kokkos::isfinite(c.area) || c.area < Real{0}) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        if (c.area == Real{0}) return;

        const math::Vector3<Real> n{c.nx, c.ny, c.nz};
        const Real mu = static_cast<Real>(viscosity(c));
        const Real bulk = static_cast<Real>(bulk_viscosity(c));
        const auto grad = numerics::viscous::velocity_gradient<Real>(gu, gv, gw);
        const auto tau_n = numerics::viscous::NewtonianStress{}.traction(grad, n, mu, bulk);
        if (!tau_n.valid()) {
            flags.set(tau_n.status == numerics::viscous::Status::InvalidCoefficient
                          ? AssemblyFlag::BadViscosity
                          : AssemblyFlag::BadSystem);
            return;
        }
        const math::Vector3<Real> grad_u_n{gu.dot(n), gv.dot(n), gw.dot(n)};
        const auto force = (tau_n.value - grad_u_n * mu) * c.area;
        if (!math::isfinite(force)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }

        const std::size_t owner = static_cast<std::size_t>(c.owner);
        atomic_add_checked(rhs_x, owner, force.x, flags);
        atomic_add_checked(rhs_y, owner, force.y, flags);
        atomic_add_checked(rhs_z, owner, force.z, flags);
        if (is_inner && c.neighbour < n_own) {
            const std::size_t neigh = static_cast<std::size_t>(c.neighbour);
            atomic_add_checked(rhs_x, neigh, -force.x, flags);
            atomic_add_checked(rhs_y, neigh, -force.y, flags);
            atomic_add_checked(rhs_z, neigh, -force.z, flags);
        }
    }
};

} // namespace detail

/// @brief Adds the explicit transpose/dilatation viscous term `div(tau_rem)` to the momentum RHS/residual.
/// @tparam Real Floating-point type used for face interpolation, stress evaluation, and flux scaling.
/// @tparam Policy `TransposeViscous` to assemble, or `NoTransposeViscous` to skip at compile time.
/// @tparam Space Kokkos memory space of the borrowed mesh and optional geometry cache.
/// @tparam RhsX Writable rank-one owned-cell RHS or residual view for x-momentum.
/// @tparam RhsY Writable rank-one owned-cell RHS or residual view for y-momentum.
/// @tparam RhsZ Writable rank-one owned-cell RHS or residual view for z-momentum.
/// @tparam GradU Device-callable cell gradient reader for u-velocity (owned plus MPI ghosts).
/// @tparam GradV Device-callable cell gradient reader for v-velocity (owned plus MPI ghosts).
/// @tparam GradW Device-callable cell gradient reader for w-velocity (owned plus MPI ghosts).
/// @tparam Viscosity Device-callable returning dynamic shear viscosity `mu >= 0` for a face context.
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam BulkViscosity Device-callable returning bulk viscosity `zeta >= 0` (defaults to zero).
/// @param mesh Borrowed device mesh with `FaceCells`, `CellGeometry`, and `FaceGeometry`.
/// @param aux_geometry Optional cached diffusion metrics (`{}` computes weights on demand).
/// @param rhs_x Initialized owned-cell RHS or residual view for x-momentum (incremented).
/// @param rhs_y Initialized owned-cell RHS or residual view for y-momentum (incremented).
/// @param rhs_z Initialized owned-cell RHS or residual view for z-momentum (incremented).
/// @param grad_u Cell gradient reader for u-velocity with current MPI ghosts.
/// @param grad_v Cell gradient reader for v-velocity with current MPI ghosts.
/// @param grad_w Cell gradient reader for w-velocity with current MPI ghosts.
/// @param viscosity Dynamic shear viscosity provider accepting `scalar::diffusion::InteriorFaceContext<Real>`.
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @param bulk_viscosity Bulk viscosity provider (defaults to uniform zero per Stokes' hypothesis).
/// @param time Physical evaluation time passed to face providers.
/// @param policy Zero-overhead policy tag (`TransposeViscous{}` or `NoTransposeViscous{}`).
/// @details Computes `tau_rem * n = tau * n - mu * (grad(u) * n)` using `numerics::viscous::NewtonianStress`,
/// matching `mu * grad(u)^T + (zeta - 2/3 * mu) * div(u) * I`. Following the `r = b - A * u` convention,
/// each face adds `+A_f * tau_rem * n_f` to its owner and `-A_f * tau_rem * n_f` to an owned neighbour.
/// Under `NoTransposeViscous`, the function returns immediately with no validation or kernel launch.
template<class Real = ComputeReal, class Policy = TransposeViscous,
         class Space, class RhsX, class RhsY, class RhsZ,
         class GradU, class GradV, class GradW,
         class Viscosity, class Status,
         class BulkViscosity = transport::UniformCoefficient<Real>>
void add_transpose_viscous_async(mesh::device::MeshView<Space> mesh,
                                 mesh::device::AuxGeometryView<Space> aux_geometry,
                                 RhsX rhs_x, RhsY rhs_y, RhsZ rhs_z,
                                 GradU grad_u, GradV grad_v, GradW grad_w,
                                 Viscosity viscosity, Status& status,
                                 BulkViscosity bulk_viscosity = BulkViscosity{Real{0}},
                                 std::type_identity_t<Real> time = Real{0},
                                 Policy policy = {}) {
    (void)policy;
    using PolicyTag = std::remove_cvref_t<Policy>;
    static_assert(std::is_same_v<PolicyTag, NoTransposeViscous> || std::is_same_v<PolicyTag, TransposeViscous>,
                  "Incompressible transpose viscous: policy must be NoTransposeViscous or TransposeViscous");
    if constexpr (std::is_same_v<PolicyTag, NoTransposeViscous>) {
        return;
    } else {
        using Exec = typename std::remove_cvref_t<Status>::execution_space;
        using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
        using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

        static_assert(std::is_floating_point_v<Real>);
        static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                      "Incompressible transpose viscous: mesh memory space is not accessible from execution space");

        mpi::guarded([&] {
            mpi::require(std::isfinite(time), "Incompressible transpose viscous: time must be finite");
            mpi::require(mesh.sizes.n_own >= 0 && mesh.sizes.n_cells >= mesh.sizes.n_own &&
                             mesh.sizes.n_inner_faces >= 0 && mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                             mesh.has(mesh::device::MeshData::FaceCells |
                                      mesh::device::MeshData::CellGeometry |
                                      mesh::device::MeshData::FaceGeometry),
                         "Incompressible transpose viscous: attach face connectivity, cell geometry, and face geometry");

            const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
            const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
            scalar::detail::validate_output<Exec>(rhs_x, owned);
            scalar::detail::validate_output<Exec>(rhs_y, owned);
            scalar::detail::validate_output<Exec>(rhs_z, owned);
            mpi::require(rhs_x.extent(0) == owned && rhs_y.extent(0) == owned && rhs_z.extent(0) == owned,
                         "Incompressible transpose viscous: RHS component extents must match owned cell count");
            detail::validate_gradients<Exec>(grad_u, cells);
            detail::validate_gradients<Exec>(grad_v, cells);
            detail::validate_gradients<Exec>(grad_w, cells);
            detail::validate_face_coefficient<Exec>(mesh, viscosity);
            detail::validate_face_coefficient<Exec>(mesh, bulk_viscosity);

            if (mesh.sizes.n_faces == 0) return;

            const auto& exec = status.execution_space_instance();
            const auto flags = status.template device_flags<DiagnosticGroup>(exec);
            const scalar::diffusion::StencilData<Space> stencil(mesh, {}, aux_geometry);
            Kokkos::parallel_for("incompressible/transpose_viscous", Range(exec, 0, mesh.sizes.n_faces),
                detail::TransposeViscousKernel<Space, Real, RhsX, RhsY, RhsZ, GradU, GradV, GradW,
                                               Viscosity, BulkViscosity, Flags>{
                    stencil, mesh.sizes.n_own, mesh.sizes.n_cells, mesh.sizes.n_inner_faces,
                    rhs_x, rhs_y, rhs_z, grad_u, grad_v, grad_w,
                    viscosity, bulk_viscosity, flags, time});
        });
    }
}

} // namespace krona::transport::incompressible
