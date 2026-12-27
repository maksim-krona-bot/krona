#pragma once

#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/transport/scalar/detail/views.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace krona::transport::incompressible {

/// @brief Tolerances and failure policy for the global pure-Neumann RHS compatibility check.
/// @details Compatibility requires `|sum(rhs)| <= absolute_tolerance + relative_tolerance * scale`.
/// If `rhs` or `mass_flux` uses narrower storage than `AccumulationReal` (such as `StorageReal` in `MIXED`),
/// size `relative_tolerance` to match that narrower storage precision.
struct CompatibilityOptions {
    AccumulationReal relative_tolerance =
        std::max(static_cast<AccumulationReal>(1.0e-10),
                 static_cast<AccumulationReal>(1024) * std::numeric_limits<AccumulationReal>::epsilon()); ///< Relative tolerance against `scale`.
    AccumulationReal absolute_tolerance = AccumulationReal{0};                                            ///< Absolute tolerance on global imbalance.
    bool fail_on_incompatible = true;                                                                     ///< Abort cleanly via `mpi::fatal` when incompatible.
};

/// @brief Result of the global pure-Neumann anchor and compatibility check performed before pinning.
struct CompatibilityReport {
    bool anchored = false;              ///< True when at least one rank has a diffusive boundary anchor.
    bool compatible = true;             ///< True when anchored or global imbalance satisfies the tolerance.
    AccumulationReal imbalance = 0;     ///< Global sum of `rhs` across all owned cells (zero when anchored).
    AccumulationReal scale = 0;         ///< Global reference magnitude used in the relative check (zero when anchored).
    AccumulationReal boundary_flux = 0; ///< Global net outward boundary mass flux when `mass_flux` is supplied.
};

namespace detail {

/// @brief Reduction accumulator for global RHS sum and magnitude sum.
struct SumPair {
    AccumulationReal signed_sum = 0; ///< Sum of signed values.
    AccumulationReal abs_sum = 0;    ///< Sum of absolute values.

    /// @brief Combines two partial reduction pairs.
    /// @param other Partial pair to accumulate into `*this`.
    KOKKOS_INLINE_FUNCTION void operator+=(const SumPair& other) noexcept {
        signed_sum += other.signed_sum;
        abs_sum += other.abs_sum;
    }
};

/// @brief Reduces `sum(view(i))` and `sum(|view(i)|)` over `[begin, end)` on device.
/// @tparam View Readable rank-one floating-point view.
template<class View>
struct SignedAndAbsSum {
    View view; ///< Source array read over `[begin, end)`.

    /// @brief Accumulates `view(i)` and `|view(i)|` into `acc`.
    /// @param i Local index within the reduced range.
    /// @param acc Running partial pair of signed and absolute sums.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex i, SumPair& acc) const {
        const AccumulationReal v = static_cast<AccumulationReal>(view(static_cast<std::size_t>(i)));
        acc.signed_sum += v;
        acc.abs_sum += Kokkos::abs(v);
    }
};

/// @brief Shared implementation for the global pure-Neumann RHS compatibility reduction.
/// @tparam Exec Kokkos execution space used to reduce the device views.
/// @tparam RhsView Readable rank-one owned-cell RHS view.
/// @tparam FluxView Readable rank-one face mass flow rate view (empty when unused).
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param exec Execution space instance used for local reductions.
/// @param rhs Pressure-correction RHS over owned cells (before pinning).
/// @param mass_flux Optional face mass flow rates for boundary-flux imbalance and scaling.
/// @param inner_faces First boundary face ID in `mass_flux`.
/// @param total_faces End of the boundary face range in `mass_flux`.
/// @param include_boundary_flux True when `mass_flux` supplies the boundary flux range.
/// @param local_anchor True when this rank has a local Dirichlet diffusion anchor.
/// @param options Tolerance and failure policy.
/// @return Global `CompatibilityReport`.
template<class Exec, class RhsView, class FluxView>
CompatibilityReport check_compatibility_impl(mpi::CommView comm, const Exec& exec, RhsView rhs,
                                             FluxView mass_flux, LocalIndex inner_faces,
                                             LocalIndex total_faces, bool include_boundary_flux,
                                             bool local_anchor, const CompatibilityOptions& options) {
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    return mpi::guarded([&]() -> CompatibilityReport {
        mpi::require(std::isfinite(options.relative_tolerance) && options.relative_tolerance >= AccumulationReal{0} &&
                         std::isfinite(options.absolute_tolerance) && options.absolute_tolerance >= AccumulationReal{0},
                     "Incompressible continuity: compatibility tolerances must be finite and nonnegative");
        const LocalIndex n_own = static_cast<LocalIndex>(rhs.extent(0));
        scalar::detail::validate_view<Exec>(rhs, static_cast<std::size_t>(n_own));
        if (include_boundary_flux)
            scalar::detail::validate_view<Exec>(mass_flux, static_cast<std::size_t>(total_faces));

        const std::int32_t local_flag = local_anchor ? 1 : 0;
        const bool anchored = mpi::allreduce<mpi::Reduction::logical_or>(comm, local_flag) != 0;
        if (anchored) return {true, true, AccumulationReal{0}, AccumulationReal{0}, AccumulationReal{0}};

        SumPair rhs_sums{};
        if (n_own > 0) {
            Kokkos::parallel_reduce("incompressible/continuity_rhs_sum", Policy(exec, 0, n_own),
                SignedAndAbsSum<RhsView>{rhs}, rhs_sums);
        }
        SumPair bf_sums{};
        if (include_boundary_flux && total_faces > inner_faces) {
            Kokkos::parallel_reduce("incompressible/continuity_boundary_sum",
                Policy(exec, inner_faces, total_faces),
                SignedAndAbsSum<FluxView>{mass_flux}, bf_sums);
        }

        const std::array<AccumulationReal, 4> local{
            rhs_sums.signed_sum, rhs_sums.abs_sum, bf_sums.signed_sum, bf_sums.abs_sum};
        std::array<AccumulationReal, 4> global{};
        mpi::allreduce<mpi::Reduction::sum>(comm, std::span<const AccumulationReal>{local},
                                            std::span<AccumulationReal>{global});

        const AccumulationReal imbalance = global[0];
        const AccumulationReal scale = std::max(global[1], global[3]);
        const AccumulationReal bf_net = global[2];
        const bool finite = std::isfinite(imbalance) && std::isfinite(scale) && std::isfinite(bf_net);
        const AccumulationReal limit = options.absolute_tolerance + options.relative_tolerance * scale;
        const bool compatible = finite && (std::abs(imbalance) <= limit);
        if (!compatible && options.fail_on_incompatible)
            mpi::fatal("Incompressible continuity: incompatible pure-Neumann pressure-correction RHS");
        return {false, compatible, imbalance, scale, bf_net};
    });
}

} // namespace detail

/// @brief Collectively checks global anchor presence and pure-Neumann RHS compatibility before pinning.
/// @tparam Exec Kokkos execution space used for device reductions.
/// @tparam RhsView Readable rank-one owned-cell RHS view (`extent == n_own`).
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param exec Execution space instance used for local reductions.
/// @param rhs Fully assembled pressure-correction RHS over owned cells (must be read BEFORE pinning).
/// @param local_anchor Result of `transport::scalar::has_local_diffusion_anchor(report)` on this rank.
/// @param options Compatibility tolerances and failure policy.
/// @return `CompatibilityReport` with global anchor status, imbalance, and reference scale.
/// @details Blocking and collective: call on every rank in `comm` before `pin_pressure_system_async()`,
/// because zeroing `b_k` hides any global imbalance. Assumes a single connected mesh domain.
template<class Exec, class RhsView>
[[nodiscard]] CompatibilityReport check_pressure_compatibility(
    mpi::CommView comm, const Exec& exec, RhsView rhs, bool local_anchor,
    const CompatibilityOptions& options = {}) {
    Kokkos::View<const AccumulationReal*, typename Exec::memory_space> empty_flux;
    return detail::check_compatibility_impl(comm, exec, rhs, empty_flux, 0, 0, false, local_anchor, options);
}

/// @brief Collectively checks global anchor presence and pure-Neumann RHS compatibility using boundary flux scale.
/// @tparam Exec Kokkos execution space used for device reductions.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam RhsView Readable rank-one owned-cell RHS view (`extent == n_own`).
/// @tparam FluxView Readable rank-one signed face mass flow rate view (`extent >= n_faces`).
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param exec Execution space instance used for local reductions.
/// @param mesh Borrowed device mesh view supplying `n_inner_faces` and `n_faces`.
/// @param rhs Fully assembled pressure-correction RHS over owned cells (must be read BEFORE pinning).
/// @param mass_flux Predicted face mass flow rates `m_f^*` used for boundary flux imbalance and scale.
/// @param local_anchor Result of `transport::scalar::has_local_diffusion_anchor(report)` on this rank.
/// @param options Compatibility tolerances and failure policy.
/// @return `CompatibilityReport` including the global net outward boundary flux when unanchored.
/// @details Blocking and collective: call before `pin_pressure_system_async()`. Internal nonorthogonal
/// flux corrections cancel identically across owned faces, leaving boundary imbalance, any `int d(rho)/dt dV`,
/// and rounding error. Assumes a single connected mesh domain.
template<class Exec, class Space, class RhsView, class FluxView>
[[nodiscard]] CompatibilityReport check_pressure_compatibility(
    mpi::CommView comm, const Exec& exec, mesh::device::MeshView<Space> mesh,
    RhsView rhs, FluxView mass_flux, bool local_anchor,
    const CompatibilityOptions& options = {}) {
    mpi::require(mesh.sizes.faces_grouped && mesh.sizes.n_own >= 0 &&
                     mesh.sizes.n_inner_faces >= 0 && mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                     rhs.extent(0) == static_cast<std::size_t>(mesh.sizes.n_own),
                 "Incompressible continuity: mesh/RHS mismatch in compatibility check");
    return detail::check_compatibility_impl(
        comm, exec, rhs, mass_flux, mesh.sizes.n_inner_faces, mesh.sizes.n_faces,
        true, local_anchor, options);
}

} // namespace krona::transport::incompressible
