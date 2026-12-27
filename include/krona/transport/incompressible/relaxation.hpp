#pragma once

#include <krona/mpi/error.hpp>
#include <krona/diagnostics/device_flags.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/detail/views.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Zero-allocation identity diagonal entry map for scratch boundary-diagonal buffers.
/// @tparam Space Kokkos memory space tag matching the scratch buffer.
/// @details Compatible with `add_momentum_boundary_async()` as `entries.diagonal` so the per-cell
/// viscous boundary diagonal is accumulated into an `n_own` scratch view without allocating an index map.
template<class Space>
struct IdentityDiagonal {
    using memory_space = Space; ///< Memory space tag satisfying `Kokkos::SpaceAccessibility` checks.
    std::size_t count = 0;      ///< Number of owned cells covered by this identity mapping.

    /// @brief Returns the number of owned cells along axis 0.
    /// @return `count`.
    KOKKOS_INLINE_FUNCTION std::size_t extent(int) const noexcept { return count; }

    /// @brief Maps an owned cell index directly to the matching scratch slot.
    /// @param cell Owned cell index.
    /// @return `cell`.
    KOKKOS_INLINE_FUNCTION std::size_t operator()(std::size_t cell) const noexcept { return cell; }
};

namespace detail {

/// @brief Merges scratch boundary diagonal entries into the shared matrix and adjusts delta-form residuals.
/// @tparam Real Floating-point arithmetic type used for `bc_diag * u_k`.
/// @tparam Values Writable rank-one matrix coefficient view indexed by native entry ID.
/// @tparam Diagonal Entry-map view or duck-typed callable returning the diagonal slot for an owned cell.
/// @tparam BcDiag Readable rank-one scratch view of nonnegative boundary diagonal contributions.
/// @tparam Ux Readable rank-one view of current x-velocity values (owned cells or extended).
/// @tparam Uy Readable rank-one view of current y-velocity values (owned cells or extended).
/// @tparam Uz Readable rank-one view of current z-velocity values (owned cells or extended).
/// @tparam Rx Writable rank-one owned-cell residual view for x-momentum.
/// @tparam Ry Writable rank-one owned-cell residual view for y-momentum.
/// @tparam Rz Writable rank-one owned-cell residual view for z-momentum.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Real, class Values, class Diagonal, class BcDiag,
         class Ux, class Uy, class Uz, class Rx, class Ry, class Rz, class Flags>
struct MergeBoundaryDiagonalKernel {
    Values values;     ///< Shared momentum matrix coefficients.
    Diagonal diagonal; ///< Owned-cell to matrix diagonal entry map.
    BcDiag bc_diag;    ///< Per-cell viscous boundary diagonal scratch buffer.
    Ux u_x;            ///< Current iterate x-velocity values `u_k`.
    Uy u_y;            ///< Current iterate y-velocity values `v_k`.
    Uz u_z;            ///< Current iterate z-velocity values `w_k`.
    Rx r_x;            ///< Delta-form residual for x-momentum.
    Ry r_y;            ///< Delta-form residual for y-momentum.
    Rz r_z;            ///< Delta-form residual for z-momentum.
    Flags flags;       ///< Diagnostics for the open assembly batch.

    /// @brief Adds `bc_diag(i)` to `values(diagonal(i))` and subtracts `bc_diag(i) * u_k(i)` from `r_c(i)`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        const Real d_bc = static_cast<Real>(bc_diag(i));
        const Real ux = static_cast<Real>(u_x(i));
        const Real uy = static_cast<Real>(u_y(i));
        const Real uz = static_cast<Real>(u_z(i));
        if (!Kokkos::isfinite(d_bc) || d_bc < Real{0} ||
            !Kokkos::isfinite(ux) || !Kokkos::isfinite(uy) || !Kokkos::isfinite(uz)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const std::size_t diag_index = static_cast<std::size_t>(diagonal(i));
        if (diag_index >= values.extent(0)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        if (d_bc == Real{0}) return;
        add_checked(values, diag_index, d_bc, flags);
        add_checked(r_x, i, -d_bc * ux, flags);
        add_checked(r_y, i, -d_bc * uy, flags);
        add_checked(r_z, i, -d_bc * uz, flags);
    }
};

/// @brief Applies implicit Patankar under-relaxation to the shared diagonal and extracts `d_P = V_P / a_P_eff`.
/// @tparam Real Floating-point arithmetic type used for `a_P / alpha_u` and `V_P / a_P_eff`.
/// @tparam Values Writable rank-one matrix coefficient view indexed by native entry ID.
/// @tparam Diagonal Entry-map view or duck-typed callable returning the diagonal slot for an owned cell.
/// @tparam Volumes Readable rank-one cell volume view indexed by owned cell ID.
/// @tparam DOut Writable rank-one output view receiving `d_P` for owned cells.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Real, class Values, class Diagonal, class Volumes, class DOut, class Flags>
struct ApplyRelaxationKernel {
    Values values;     ///< Shared momentum matrix coefficients updated in place.
    Diagonal diagonal; ///< Owned-cell to matrix diagonal entry map.
    Volumes volumes;   ///< Owned cell volumes.
    DOut d_out;        ///< Output `d_P = V_P / a_P_eff` values (owned prefix updated).
    Real alpha_u;      ///< Velocity under-relaxation factor in `(0, 1]`.
    Flags flags;       ///< Diagnostics for the open assembly batch.

    /// @brief Scales the diagonal entry to `a_P / alpha_u` and stores `d_P = V_P / a_P_eff`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using MatrixValue = typename Values::non_const_value_type;
        using DValue = typename DOut::non_const_value_type;
        const std::size_t diag_index = static_cast<std::size_t>(diagonal(i));
        if (diag_index >= values.extent(0)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const Real a_p = static_cast<Real>(values(diag_index));
        const Real volume = static_cast<Real>(volumes(i));
        if (!Kokkos::isfinite(a_p) || !(a_p > Real{0}) ||
            !Kokkos::isfinite(volume) || !(volume > Real{0})) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const Real a_eff = (alpha_u == Real{1}) ? a_p : (a_p / alpha_u);
        const MatrixValue stored_a = static_cast<MatrixValue>(a_eff);
        const Real d_p = volume / a_eff;
        const DValue stored_d = static_cast<DValue>(d_p);
        if (!Kokkos::isfinite(a_eff) || !Kokkos::isfinite(stored_a) || !(stored_a > MatrixValue{0}) ||
            !Kokkos::isfinite(d_p) || !Kokkos::isfinite(stored_d) || !(stored_d > DValue{0})) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        values(diag_index) = stored_a;
        d_out(i) = stored_d;
    }
};

} // namespace detail

/// @brief Merges the `bc_diag` scratch buffer from `add_momentum_boundary_async()` into the shared system.
/// @tparam Real Floating-point arithmetic type used for `bc_diag * u_k`.
/// @tparam Matrix Matrix view exposing writable `values` and `entries.diagonal` (no `linalg` dependency).
/// @tparam BcDiag Readable rank-one scratch view holding per-cell nonnegative boundary diagonal entries.
/// @tparam Ux Readable rank-one view of current x-velocity values (`extent >= n_own`).
/// @tparam Uy Readable rank-one view of current y-velocity values (`extent >= n_own`).
/// @tparam Uz Readable rank-one view of current z-velocity values (`extent >= n_own`).
/// @tparam Rx Writable rank-one owned-cell delta-form residual view for x-momentum.
/// @tparam Ry Writable rank-one owned-cell delta-form residual view for y-momentum.
/// @tparam Rz Writable rank-one owned-cell delta-form residual view for z-momentum.
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @param matrix Shared momentum matrix view holding `values` and `entries.diagonal`.
/// @param bc_diag Scratch buffer filled by `add_momentum_boundary_async()` using `IdentityDiagonal`.
/// @param u_x Current iterate x-velocity values (may include trailing ghost slots).
/// @param u_y Current iterate y-velocity values (may include trailing ghost slots).
/// @param u_z Current iterate z-velocity values (may include trailing ghost slots).
/// @param r_x Delta-form residual for x-momentum (decremented by `bc_diag * u_x`).
/// @param r_y Delta-form residual for y-momentum (decremented by `bc_diag * u_y`).
/// @param r_z Delta-form residual for z-momentum (decremented by `bc_diag * u_z`).
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @details Adds `bc_diag(i)` to `matrix.values(matrix.entries.diagonal(i))` once and subtracts
/// `bc_diag(i) * u_k_c(i)` from each component residual `r_c(i)` so `r_c = b_c - A * u_k_c` matches
/// the assembled shared diagonal without tripling it. Keep inputs disjoint from written outputs.
template<class Real = ComputeReal, class Matrix, class BcDiag,
         class Ux, class Uy, class Uz, class Rx, class Ry, class Rz, class Status>
void merge_momentum_boundary_diagonal_async(Matrix matrix, BcDiag bc_diag,
                                            Ux u_x, Uy u_y, Uz u_z,
                                            Rx r_x, Ry r_y, Rz r_z,
                                            Status& status) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(std::is_floating_point_v<Real>);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename decltype(matrix.entries.diagonal)::memory_space>::accessible,
                  "Incompressible relaxation: diagonal entry map is not accessible from execution space");

    mpi::guarded([&] {
        const std::size_t rows = bc_diag.extent(0);
        transport::detail::validate_output<Exec>(matrix.values, matrix.values.extent(0));
        transport::detail::validate_view<Exec>(bc_diag, rows);
        transport::detail::validate_view<Exec>(u_x, rows);
        transport::detail::validate_view<Exec>(u_y, rows);
        transport::detail::validate_view<Exec>(u_z, rows);
        transport::detail::validate_output<Exec>(r_x, rows);
        transport::detail::validate_output<Exec>(r_y, rows);
        transport::detail::validate_output<Exec>(r_z, rows);
        mpi::require(matrix.entries.diagonal.extent(0) == rows &&
                         r_x.extent(0) == rows && r_y.extent(0) == rows && r_z.extent(0) == rows,
                     "Incompressible relaxation: incompatible boundary-diagonal merge extents");
        if (rows == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/merge_boundary_diagonal", Range(exec, 0, rows),
            detail::MergeBoundaryDiagonalKernel<Real, decltype(matrix.values),
                                                decltype(matrix.entries.diagonal),
                                                BcDiag, Ux, Uy, Uz, Rx, Ry, Rz, Flags>{
                matrix.values, matrix.entries.diagonal, bc_diag,
                u_x, u_y, u_z, r_x, r_y, r_z, flags});
    });
}

/// @brief Applies delta-form implicit Patankar under-relaxation and extracts `d_P = V_P / a_P_eff`.
/// @tparam Real Floating-point arithmetic type used for `a_P / alpha_u` and `V_P / a_P_eff`.
/// @tparam Matrix Matrix view exposing writable `values` and `entries.diagonal` (no `linalg` dependency).
/// @tparam Volumes Readable rank-one cell volume view indexed by owned cell ID.
/// @tparam DOut Writable rank-one output view receiving `d_P` (`extent >= n_own`).
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @param matrix Unrelaxed shared momentum matrix view updated in place to `a_P_eff = a_P / alpha_u`.
/// @param volumes Owned cell volumes (`extent == n_own`).
/// @param d_out Output field storing `d_P = V_P / a_P_eff` in `[0, n_own)` (may include ghost slots).
/// @param alpha_u Momentum under-relaxation factor, finite and in `(0, 1]`.
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @details No RHS shift is applied because in delta form `(A + D) * du = b - A * u_k` the Patankar shift
/// `D * u_k` cancels out identically. Halo-exchange `d_out` before evaluating Rhie-Chow face fluxes.
template<class Real = ComputeReal, class Matrix, class Volumes, class DOut, class Status>
void apply_momentum_relaxation_async(Matrix matrix, Volumes volumes, DOut d_out,
                                     std::type_identity_t<Real> alpha_u, Status& status) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(std::is_floating_point_v<Real>);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename decltype(matrix.entries.diagonal)::memory_space>::accessible,
                  "Incompressible relaxation: diagonal entry map is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(std::isfinite(alpha_u) && alpha_u > Real{0} && alpha_u <= Real{1},
                     "Incompressible relaxation: alpha_u must be finite and in (0, 1]");
        const std::size_t rows = matrix.entries.diagonal.extent(0);
        transport::detail::validate_output<Exec>(matrix.values, matrix.values.extent(0));
        transport::detail::validate_view<Exec>(volumes, rows);
        transport::detail::validate_output<Exec>(d_out, rows);
        if (rows == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/apply_relaxation", Range(exec, 0, rows),
            detail::ApplyRelaxationKernel<Real, decltype(matrix.values),
                                          decltype(matrix.entries.diagonal),
                                          Volumes, DOut, Flags>{
                matrix.values, matrix.entries.diagonal, volumes, d_out, alpha_u, flags});
    });
}

} // namespace krona::transport::incompressible
