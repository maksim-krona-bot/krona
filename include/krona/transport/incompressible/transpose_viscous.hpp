#pragma once

#include <krona/boundary/patches.hpp>
#include <krona/math/vector3.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/viscous/constitutive.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/incompressible/boundary/detail/common.hpp>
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

/// @brief Verifies that the boundary manager borrows the same compute mesh as `mesh`.
/// @tparam Space Kokkos memory space of the borrowed mesh view.
/// @tparam Boundary Instantiation of `boundary::physical::Manager`.
/// @param mesh Primary compute mesh passed to `add_transpose_viscous_async()`.
/// @param boundary Physical boundary manager supplying patch conditions for boundary faces.
template<class Space, class Boundary>
void validate_transpose_boundary(mesh::device::MeshView<Space> mesh, const Boundary& boundary) {
    const auto b = boundary.geometry_view();
    const auto& g = mesh.geometry;
    mpi::require(b.n_cells == mesh.sizes.n_cells && b.n_inner_faces == mesh.sizes.n_inner_faces &&
                     b.face_owner.data() == mesh.connectivity.face_owner.data() &&
                     b.cell_x.data() == g.cell_centroid_x.data() &&
                     b.cell_y.data() == g.cell_centroid_y.data() &&
                     b.cell_z.data() == g.cell_centroid_z.data() &&
                     b.face_x.data() == g.face_centroid_x.data() &&
                     b.face_y.data() == g.face_centroid_y.data() &&
                     b.face_z.data() == g.face_centroid_z.data() &&
                     b.normal_x.data() == g.face_normal_x.data() &&
                     b.normal_y.data() == g.face_normal_y.data() &&
                     b.normal_z.data() == g.face_normal_z.data() &&
                     b.face_area.data() == g.face_area.data(),
                 "Incompressible transpose viscous: boundary manager must use the same compute mesh");
}

/// @brief Evaluates the remainder viscous force `A_f * (tau - mu * grad(u)) * n_f` on one face.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Viscosity Device-callable returning dynamic shear viscosity `mu >= 0`.
/// @tparam BulkViscosity Device-callable returning bulk viscosity `zeta >= 0`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
/// @param c Face context supplying outward unit normal, area, and evaluation time.
/// @param stored_normal Outward unit normal in its original `GeometryReal` storage precision for unit-length validation.
/// @param gu Interpolated or owner-cell gradient of u-velocity.
/// @param gv Interpolated or owner-cell gradient of v-velocity.
/// @param gw Interpolated or owner-cell gradient of w-velocity.
/// @param viscosity Dynamic shear viscosity provider.
/// @param bulk_viscosity Bulk viscosity provider.
/// @param free_slip When true (for `SlipWall` and `Symmetry`), keeps only the normal traction component.
/// @param flags Batch diagnostics flagged on invalid viscosity, geometry, or gradient inputs.
/// @param force_out Receives the integrated remainder viscous force on success.
/// @return True when a valid finite force was computed and should be accumulated.
template<class Real, class Viscosity, class BulkViscosity, class Flags>
KOKKOS_INLINE_FUNCTION bool evaluate_remainder_force(
    const scalar::diffusion::InteriorFaceContext<Real>& c,
    math::Vector3<GeometryReal> stored_normal,
    math::Vector3<Real> gu, math::Vector3<Real> gv, math::Vector3<Real> gw,
    const Viscosity& viscosity, const BulkViscosity& bulk_viscosity,
    bool free_slip, Flags flags, math::Vector3<Real>& force_out) {
    if (!Kokkos::isfinite(c.area) || c.area < Real{0}) {
        flags.set(AssemblyFlag::BadSystem);
        return false;
    }
    if (c.area == Real{0}) return false;

    const math::Vector3<Real> n{c.nx, c.ny, c.nz};
    const Real mu = static_cast<Real>(viscosity(c));
    const Real bulk = static_cast<Real>(bulk_viscosity(c));
    const auto grad = numerics::viscous::velocity_gradient<Real>(gu, gv, gw);
    // Keep the normal in GeometryReal so mixed-precision calls use the stored-normal unit tolerance.
    const auto tau_n = numerics::viscous::NewtonianStress{}.traction(grad, stored_normal, mu, bulk);
    if (!tau_n.valid()) {
        flags.set(tau_n.status == numerics::viscous::Status::InvalidCoefficient
                      ? AssemblyFlag::BadViscosity
                      : AssemblyFlag::BadSystem);
        return false;
    }
    const math::Vector3<Real> grad_u_n{gu.dot(n), gv.dot(n), gw.dot(n)};
    math::Vector3<Real> remainder = tau_n.value - grad_u_n * mu;
    if (free_slip) remainder = n * (remainder.dot(n) / n.norm2());
    const auto force = remainder * c.area;
    if (!math::isfinite(force)) {
        flags.set(AssemblyFlag::BadSystem);
        return false;
    }
    force_out = force;
    return true;
}

/// @brief Gathers inner-face viscous forces into one owned momentum row.
/// @tparam Space Memory space of the borrowed mesh, adjacency, and geometry views.
/// @tparam Real Floating-point arithmetic type used for face interpolation and stress evaluation.
/// @tparam RhsX Writable rank-one owned-cell RHS/residual view for x-momentum.
/// @tparam RhsY Writable rank-one owned-cell RHS/residual view for y-momentum.
/// @tparam RhsZ Writable rank-one owned-cell RHS/residual view for z-momentum.
/// @tparam GradU Device-callable cell gradient reader for u-velocity.
/// @tparam GradV Device-callable cell gradient reader for v-velocity.
/// @tparam GradW Device-callable cell gradient reader for w-velocity.
/// @tparam Viscosity Device-callable returning dynamic shear viscosity `mu >= 0`.
/// @tparam BulkViscosity Device-callable returning bulk viscosity `zeta >= 0`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class RhsX, class RhsY, class RhsZ,
         class GradU, class GradV, class GradW, class Viscosity, class BulkViscosity, class Flags>
struct TransposeViscousInnerKernel {
    scalar::diffusion::StencilData<Space> stencil; ///< Borrowed mesh, cell-to-face rows, and face metrics.
    LocalIndex n_inner_faces;                      ///< End of the interior and MPI-interface face range.
    LocalIndex n_cells;                            ///< Number of real cells (owned plus MPI ghosts).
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

    /// @brief Adds the signed sum of incident inner-face forces to this owned row.
    /// @param cell Local index of an owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        using SumReal = std::common_type_t<Real, AccumulationReal,
            typename RhsX::non_const_value_type, typename RhsY::non_const_value_type,
            typename RhsZ::non_const_value_type>;
        const std::size_t i = static_cast<std::size_t>(cell);
        const auto gu_cell = read_gradient3<Real>(grad_u(i));
        const auto gv_cell = read_gradient3<Real>(grad_v(i));
        const auto gw_cell = read_gradient3<Real>(grad_w(i));
        math::Vector3<SumReal> sum{};
        bool touched = false;

        for (auto k = stencil.offsets(i); k < stencil.offsets(i + 1); ++k) {
            const auto face = stencil.faces(k);
            if (face < 0 || face >= n_inner_faces) continue;

            const std::size_t f = static_cast<std::size_t>(face);
            const auto owner = stencil.face_owner(f);
            const auto neighbour = stencil.face_neigh(f);
            const bool on_owner = owner == cell;
            const auto adjacent = on_owner ? neighbour : owner;
            if (adjacent < 0 || adjacent >= n_cells || (!on_owner && neighbour != cell)) {
                flags.set(AssemblyFlag::BadSystem);
                continue;
            }

            const auto metrics = stencil.template interior<Real, false>(face, time);
            const auto& c = metrics.context;
            const Real w_o = c.owner_weight;
            if (!(w_o >= Real{0} && w_o <= Real{1})) {
                flags.set(AssemblyFlag::BadSystem);
                continue;
            }
            const Real w_n = Real{1} - w_o;
            const std::size_t j = static_cast<std::size_t>(adjacent);
            const auto gu_adj = read_gradient3<Real>(grad_u(j));
            const auto gv_adj = read_gradient3<Real>(grad_v(j));
            const auto gw_adj = read_gradient3<Real>(grad_w(j));

            // Both cells evaluate the face in owner-to-neighbour order.
            const auto gu = (on_owner ? gu_cell : gu_adj) * w_o + (on_owner ? gu_adj : gu_cell) * w_n;
            const auto gv = (on_owner ? gv_cell : gv_adj) * w_o + (on_owner ? gv_adj : gv_cell) * w_n;
            const auto gw = (on_owner ? gw_cell : gw_adj) * w_o + (on_owner ? gw_adj : gw_cell) * w_n;
            const math::Vector3<GeometryReal> stored_normal{
                stencil.normal_x(f), stencil.normal_y(f), stencil.normal_z(f)};
            math::Vector3<Real> force{};
            if (!evaluate_remainder_force(c, stored_normal, gu, gv, gw, viscosity, bulk_viscosity,
                                          false, flags, force))
                continue;

            const auto contribution = math::cast<SumReal>(force);
            sum += on_owner ? contribution : -contribution;
            touched = true;
        }

        if (!touched) return;
        add_checked(rhs_x, i, sum.x, flags);
        add_checked(rhs_y, i, sum.y, flags);
        add_checked(rhs_z, i, sum.z, flags);
    }
};

/// @brief Accumulates `A_f * tau_rem * n_f` on one physical boundary patch, projecting slip/symmetry walls.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type used for stress evaluation and flux scaling.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical condition stored on the active boundary patch.
/// @tparam RhsX Writable rank-one owned-cell RHS/residual view for x-momentum.
/// @tparam RhsY Writable rank-one owned-cell RHS/residual view for y-momentum.
/// @tparam RhsZ Writable rank-one owned-cell RHS/residual view for z-momentum.
/// @tparam GradU Device-callable cell gradient reader for u-velocity.
/// @tparam GradV Device-callable cell gradient reader for v-velocity.
/// @tparam GradW Device-callable cell gradient reader for w-velocity.
/// @tparam Viscosity Device-callable returning dynamic shear viscosity `mu >= 0`.
/// @tparam BulkViscosity Device-callable returning bulk viscosity `zeta >= 0`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class CondReal, class Condition, class RhsX, class RhsY, class RhsZ,
         class GradU, class GradV, class GradW, class Viscosity, class BulkViscosity, class Flags>
struct TransposeViscousBoundaryKernel {
    scalar::diffusion::StencilData<Space> stencil; ///< Borrowed mesh geometry views.
    LocalIndex n_own;                              ///< Number of owned cells updated on this rank.
    Condition condition;                           ///< Physical boundary condition assigned to the active patch.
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

    /// @brief Adds `+A_f * tau_rem * n_f` to the owner cell, retaining only the normal component on slip/symmetry walls.
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Numeric = boundary::physical::condition_type_t<std::remove_cvref_t<Condition>>;
        if constexpr (!is_incompressible_condition<Numeric, CondReal>) {
            flags.set(AssemblyFlag::BadBoundary);
        } else {
            const std::size_t f = static_cast<std::size_t>(face);
            const LocalIndex owner = stencil.face_owner(f);
            if (owner < 0 || owner >= n_own) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const std::size_t o = static_cast<std::size_t>(owner);
            const math::Vector3<GeometryReal> stored_normal{
                stencil.normal_x(f), stencil.normal_y(f), stencil.normal_z(f)};
            const math::Vector3<Real> n = math::cast<Real>(stored_normal);
            const math::Vector3<Real> fc{static_cast<Real>(stencil.face_x(f)),
                                         static_cast<Real>(stencil.face_y(f)),
                                         static_cast<Real>(stencil.face_z(f))};
            const math::Vector3<Real> cc{static_cast<Real>(stencil.cell_x(o)),
                                         static_cast<Real>(stencil.cell_y(o)),
                                         static_cast<Real>(stencil.cell_z(o))};
            const scalar::diffusion::InteriorFaceContext<Real> c{
                face, owner, LocalIndex{-1}, fc.x, fc.y, fc.z, n.x, n.y, n.z,
                (fc - cc).dot(n), static_cast<Real>(stencil.area(f)), time, Real{1}};

            const auto gu = read_gradient3<Real>(grad_u(o));
            const auto gv = read_gradient3<Real>(grad_v(o));
            const auto gw = read_gradient3<Real>(grad_w(o));

            // Slip walls and symmetry planes transmit zero tangential viscous shear stress.
            constexpr bool free_slip = is_slip_or_symmetry<Numeric, CondReal>;
            math::Vector3<Real> force{};
            if (!evaluate_remainder_force(c, stored_normal, gu, gv, gw, viscosity, bulk_viscosity, free_slip, flags, force))
                return;

            atomic_add_checked(rhs_x, o, force.x, flags);
            atomic_add_checked(rhs_y, o, force.y, flags);
            atomic_add_checked(rhs_z, o, force.z, flags);
        }
    }
};

} // namespace detail

/// @brief Adds the explicit transpose/dilatation viscous term `div(tau_rem)` to the momentum RHS/residual.
/// @tparam Real Floating-point type used for face interpolation, stress evaluation, and flux scaling.
/// @tparam Policy `TransposeViscous` to assemble, or `NoTransposeViscous` to skip at compile time.
/// @tparam Space Kokkos memory space of the borrowed mesh, adjacency, and optional geometry cache.
/// @tparam Boundary Instantiation of `boundary::physical::Manager` matching `mesh`.
/// @tparam RhsX Writable rank-one owned-cell RHS or residual view for x-momentum.
/// @tparam RhsY Writable rank-one owned-cell RHS or residual view for y-momentum.
/// @tparam RhsZ Writable rank-one owned-cell RHS or residual view for z-momentum.
/// @tparam GradU Device-callable cell gradient reader for u-velocity (owned plus MPI ghosts).
/// @tparam GradV Device-callable cell gradient reader for v-velocity (owned plus MPI ghosts).
/// @tparam GradW Device-callable cell gradient reader for w-velocity (owned plus MPI ghosts).
/// @tparam Viscosity Device-callable returning dynamic shear viscosity `mu >= 0` for a face context.
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam BulkViscosity Device-callable returning bulk viscosity `zeta >= 0` (defaults to zero).
/// @param mesh Borrowed device mesh with `faces_grouped == true`, `FaceCells`, `CellGeometry`, and `FaceGeometry`.
/// @param connectivity Cell-to-face rows (`CellFaces`) for the same owned cells, required when inner faces exist.
/// @param aux_geometry Optional cached diffusion metrics (`{}` computes weights on demand).
/// @param boundary Finalized physical boundary manager borrowing the same compute mesh.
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
/// each owned cell gathers the signed forces from its incident interior/interface faces and adds the sum to its row.
/// A face contributes `+A_f * tau_rem * n_f` on the owner side and its negative on the neighbour side.
/// On `SlipWall` and `Symmetry` patches, only the normal component `n * (dot(t, n) / |n|^2)`
/// is retained so zero tangential shear stress is added, matching `transport::viscous::detail::wall_traction()`.
/// Keep the borrowed inputs and outputs alive until the queued work completes.
/// Under `NoTransposeViscous`, the function returns immediately with no validation or kernel launch.
template<class Real = ComputeReal, class Policy = TransposeViscous,
         class Space, class Boundary, class RhsX, class RhsY, class RhsZ,
         class GradU, class GradV, class GradW,
         class Viscosity, class Status,
         class BulkViscosity = transport::UniformCoefficient<Real>>
void add_transpose_viscous_async(mesh::device::MeshView<Space> mesh,
                                 mesh::device::AuxConnectivityView<Space> connectivity,
                                 mesh::device::AuxGeometryView<Space> aux_geometry,
                                 const Boundary& boundary,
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
            mpi::require(mesh.sizes.faces_grouped,
                         "Incompressible transpose viscous: faces must be grouped");
            mpi::require(mesh.sizes.n_own >= 0 && mesh.sizes.n_cells >= mesh.sizes.n_own &&
                             mesh.sizes.n_internal_faces >= 0 &&
                             mesh.sizes.n_internal_faces <= mesh.sizes.n_inner_faces &&
                             mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                             mesh.has(mesh::device::MeshData::FaceCells |
                                      mesh::device::MeshData::CellGeometry |
                                      mesh::device::MeshData::FaceGeometry),
                         "Incompressible transpose viscous: attach face connectivity, cell geometry, and face geometry");
            detail::validate_transpose_boundary(mesh, boundary);

            const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
            const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
            if (mesh.sizes.n_inner_faces > 0) {
                mpi::require(connectivity.has_cell_faces() && connectivity.n_faces == mesh.sizes.n_faces &&
                                 connectivity.n_cells_own == mesh.sizes.n_own &&
                                 connectivity.cell_faces_offsets.extent(0) == owned + 1,
                             "Incompressible transpose viscous: attach CellFaces adjacency for the compute mesh");
            }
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

            const auto& exec = status.execution_space_instance();
            mpi::require(boundary.execution_space() == exec,
                         "Incompressible transpose viscous: boundary execution instance mismatch");
            if (mesh.sizes.n_faces == 0) return;

            const auto flags = status.template device_flags<DiagnosticGroup>(exec);
            const scalar::diffusion::StencilData<Space> stencil(mesh, connectivity, aux_geometry);
            if (mesh.sizes.n_inner_faces > 0) {
                Kokkos::parallel_for("incompressible/transpose_viscous_inner",
                    Range(exec, 0, mesh.sizes.n_own),
                    detail::TransposeViscousInnerKernel<Space, Real, RhsX, RhsY, RhsZ, GradU, GradV, GradW,
                                                        Viscosity, BulkViscosity, Flags>{
                        stencil, mesh.sizes.n_inner_faces, mesh.sizes.n_cells,
                        rhs_x, rhs_y, rhs_z, grad_u, grad_v, grad_w,
                        viscosity, bulk_viscosity, flags, time});
            }
            boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
                using C = std::remove_cvref_t<decltype(condition)>;
                using CondReal = detail::boundary_real_t<std::remove_cvref_t<Boundary>>;
                Kokkos::parallel_for("incompressible/transpose_viscous_boundary",
                    Range(exec, range.begin, range.end),
                    detail::TransposeViscousBoundaryKernel<Space, Real, CondReal, C, RhsX, RhsY, RhsZ, GradU, GradV, GradW,
                                                           Viscosity, BulkViscosity, Flags>{
                        stencil, mesh.sizes.n_own, condition,
                        rhs_x, rhs_y, rhs_z, grad_u, grad_v, grad_w,
                        viscosity, bulk_viscosity, flags, time});
            });
        });
    }
}

} // namespace krona::transport::incompressible
