#pragma once

#include <krona/execution/utils.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mesh/host/halo_plan.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/mpi/error.hpp>
#include <krona/diagnostics/device_flags.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/detail/views.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Identifies the single global cell pinned to break a pure-Neumann pressure nullspace.
/// @details Scoped to a single connected mesh domain; multi-component nullspaces remain tracked separately.
struct PressurePinSelection {
    int owner_rank = -1;          ///< Lowest rank with `n_own > 0`, or `-1` if the global mesh is empty.
    LocalIndex local_cell = -1;   ///< Local owned index on `owner_rank` (`0` when present), else `-1`.
    GlobalIndex global_cell = -1; ///< Global cell ID when resolved via GIDs, else `-1`.

    /// @brief Reports whether any rank owns a cell to pin.
    /// @return True when `owner_rank >= 0`.
    [[nodiscard]] bool has_pin() const noexcept { return owner_rank >= 0; }

    /// @brief Reports whether `rank` owns the selected pinned cell.
    /// @param rank Rank index in the communicator used to build this selection.
    /// @return True when `owner_rank == rank` and `local_cell >= 0`.
    [[nodiscard]] bool is_owner(int rank) const noexcept { return owner_rank >= 0 && owner_rank == rank && local_cell >= 0; }
};

/// @brief Collectively reports whether any rank has a diffusive boundary anchor for pressure correction.
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param local_anchor Result of `transport::scalar::has_local_diffusion_anchor(report)` on this rank.
/// @return True if at least one rank contributes a positive Dirichlet boundary diagonal.
/// @details Blocking and collective (`MPI_LOR`). Assumes a single connected mesh domain.
[[nodiscard]] inline bool has_global_diffusion_anchor(mpi::CommView comm, bool local_anchor) {
    const int flag = local_anchor ? 1 : 0;
    return mpi::allreduce<mpi::Reduction::logical_or>(comm, flag) != 0;
}

/// @brief Deterministically picks the lowest rank with `n_own > 0` and its local cell `0` as the pin target.
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param n_own Number of owned cells on this rank.
/// @return `PressurePinSelection` replicated on every rank (`global_cell` remains `-1`).
/// @details Blocking and collective (`MPI_MIN`).
[[nodiscard]] inline PressurePinSelection select_pressure_pin(mpi::CommView comm, LocalIndex n_own) {
    mpi::require(n_own >= 0, "Incompressible pressure pin: n_own must be nonnegative");
    const int candidate = n_own > 0 ? comm.rank() : std::numeric_limits<int>::max();
    const int owner = mpi::allreduce<mpi::Reduction::min>(comm, candidate);
    if (owner == std::numeric_limits<int>::max()) return {};
    return {owner, comm.rank() == owner ? LocalIndex{0} : LocalIndex{-1}, GlobalIndex{-1}};
}

/// @brief Builds a device pin mask (length `n_cells`) marking the pinned owned or ghost cell using one halo exchange.
/// @tparam Exec Kokkos execution space used to initialize and exchange the mask.
/// @param mesh Borrowed device mesh with `MeshData::Halo` attached.
/// @param halo_plan Host halo plan matching `mesh`.
/// @param comm Live MPI communicator matching the neighbor ranks in `halo_plan`.
/// @param tag Valid MPI tag reserved for this setup exchange.
/// @param exec Execution space instance used for setup and halo exchange.
/// @param selection Pin target returned by `select_pressure_pin()`.
/// @return Device view of length `n_cells` containing `1` on the pinned owned or ghost slot and `0` elsewhere.
/// @details Blocking and collective. Zero host downloads of matrix entries are required.
template<class Exec>
[[nodiscard]] Kokkos::View<std::int32_t*, typename Exec::memory_space>
build_pin_mask_from_halo(mesh::device::MeshView<typename Exec::memory_space> mesh,
                         mesh::host::HaloPlanView halo_plan,
                         mpi::CommView comm, int tag, const Exec& exec,
                         const PressurePinSelection& selection) {
    using Space = typename Exec::memory_space;
    using MaskView = Kokkos::View<std::int32_t*, Space>;
    return mpi::guarded([&]() -> MaskView {
        mpi::require(mesh.sizes.n_own >= 0 && mesh.sizes.n_cells >= mesh.sizes.n_own,
                     "Incompressible pressure pin: invalid cell counts");
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        MaskView mask(Kokkos::view_alloc(exec, "incompressible/pressure_pin_mask"), cells);
        if (selection.is_owner(comm.rank())) {
            mpi::require(selection.local_cell >= 0 && selection.local_cell < mesh.sizes.n_own,
                         "Incompressible pressure pin: selected local cell is out of range");
            const auto idx = static_cast<std::size_t>(selection.local_cell);
            const auto slot = Kokkos::subview(mask, Kokkos::pair<std::size_t, std::size_t>{idx, idx + 1});
            Kokkos::deep_copy(exec, slot, std::int32_t{1});
        }
        exec.fence("Incompressible pressure pin: mask initialized");

        halo::Exchange<std::int32_t, Exec> exchange(mesh, halo_plan, comm, tag, exec);
        exchange.add_component(mask);
        exchange.prepare();
        exchange.exchange();
        return mask;
    });
}

/// @brief Builds a device pin mask (length `n_cells`) marking the pinned owned or ghost cell using global cell IDs.
/// @tparam Exec Kokkos execution space whose memory space holds the returned mask.
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param n_own Number of owned cells on this rank.
/// @param cell_gids Host global cell IDs covering `[0, n_cells)` (owned followed by MPI ghosts).
/// @param exec Execution space instance used for uploading the mask.
/// @param selection Updated in place with the broadcast `global_cell` when a pin exists.
/// @return Device view of length `cell_gids.size()` containing `1` on the pinned owned or ghost slot and `0` elsewhere.
/// @details Blocking and collective (`MPI_Bcast`). Requires no halo MPI tag.
template<class Exec>
[[nodiscard]] Kokkos::View<std::int32_t*, typename Exec::memory_space>
build_pin_mask_from_gids(mpi::CommView comm, LocalIndex n_own,
                         std::span<const GlobalIndex> cell_gids, const Exec& exec,
                         PressurePinSelection& selection) {
    using Space = typename Exec::memory_space;
    using MaskView = Kokkos::View<std::int32_t*, Space>;
    return mpi::guarded([&]() -> MaskView {
        mpi::require(n_own >= 0 && cell_gids.size() >= static_cast<std::size_t>(n_own),
                     "Incompressible pressure pin: invalid cell_gids extent");
        MaskView mask(Kokkos::view_alloc(exec, "incompressible/pressure_pin_mask"), cell_gids.size());
        if (!selection.has_pin()) return mask;

        GlobalIndex gid = -1;
        if (selection.is_owner(comm.rank())) {
            mpi::require(selection.local_cell >= 0 && selection.local_cell < n_own,
                         "Incompressible pressure pin: selected local cell is out of range");
            gid = cell_gids[static_cast<std::size_t>(selection.local_cell)];
        }
        mpi::broadcast(comm, gid, selection.owner_rank);
        selection.global_cell = gid;

        std::size_t matches = 0;
        std::size_t matched_index = 0;
        for (std::size_t i = 0; i < cell_gids.size(); ++i) {
            if (cell_gids[i] == gid) {
                matched_index = i;
                ++matches;
            }
        }
        mpi::require(matches <= 1, "Incompressible pressure pin: duplicate global cell ID in local mesh");
        if (selection.is_owner(comm.rank())) {
            mpi::require(matches == 1 && matched_index == static_cast<std::size_t>(selection.local_cell),
                         "Incompressible pressure pin: owner rank did not match its selected global cell ID");
        }
        if (matches == 1) {
            auto host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, mask);
            Kokkos::deep_copy(host, std::int32_t{0});
            host(matched_index) = std::int32_t{1};
            execution::complete(exec, [&] { Kokkos::deep_copy(exec, mask, host); });
        }
        return mask;
    });
}

namespace detail {

/// @brief Zeroes row and column off-diagonal entries on faces incident to a pinned owned or ghost cell.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam Values Writable rank-one matrix coefficient view indexed by native slot.
/// @tparam OwnerEntries Entry-map view returning `A(owner, neighbour)` for inner faces.
/// @tparam NeighbourEntries Entry-map view returning `A(neighbour, owner)` for internal faces.
/// @tparam PinMask Readable rank-one integral view marking the pinned cell (`!= 0`).
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Values, class OwnerEntries, class NeighbourEntries, class PinMask, class Flags>
struct PinFacesKernel {
    mesh::device::MeshView<Space> mesh; ///< Primary mesh connectivity (`face_owner`, `face_neigh`).
    Values values;                      ///< Matrix coefficients updated in place on device.
    OwnerEntries owner_entries;         ///< `A(owner, neighbour)` slot map for `[0, n_inner_faces)`.
    NeighbourEntries neighbour_entries; ///< `A(neighbour, owner)` slot map for `[0, n_internal_faces)`.
    PinMask is_pinned;                  ///< Cell mask marking the pinned owned or ghost cell.
    Flags flags;                        ///< Diagnostics for the open assembly batch.

    /// @brief Zeroes both off-diagonal slots (or the local column slot on an MPI cut face) when adjacent to the pin.
    /// @param face Local index in `[0, n_inner_faces)`.
    /// @details Uses atomic stores because multi-face cell pairs can map several faces to the same CSR slot.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Value = typename Values::non_const_value_type;
        const std::size_t f = static_cast<std::size_t>(face);
        const LocalIndex owner = mesh.connectivity.face_owner(f);
        const LocalIndex neighbour = mesh.connectivity.face_neigh(f);
        if (owner < 0 || owner >= mesh.sizes.n_own || neighbour < 0 || neighbour >= mesh.sizes.n_cells) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const bool owner_pinned = is_pinned(static_cast<std::size_t>(owner)) != 0;
        const bool neighbour_pinned = is_pinned(static_cast<std::size_t>(neighbour)) != 0;
        if (!owner_pinned && !neighbour_pinned) return;

        const std::size_t o_slot = static_cast<std::size_t>(owner_entries(f));
        if (o_slot >= values.extent(0)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        Kokkos::atomic_store(&values(o_slot), Value{0});

        if (face < mesh.sizes.n_internal_faces) {
            const std::size_t n_slot = static_cast<std::size_t>(neighbour_entries(f));
            if (n_slot >= values.extent(0)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            Kokkos::atomic_store(&values(n_slot), Value{0});
        }
    }
};

/// @brief Sets `rhs(k) = 0` on the owned pinned cell while preserving positive diagonal scaling.
/// @tparam Values Writable rank-one matrix coefficient view indexed by native slot.
/// @tparam RhsView Writable rank-one owned-cell RHS view.
/// @tparam Diagonal Entry-map view returning `A(cell, cell)` for owned cells.
/// @tparam PinMask Readable rank-one integral view marking the pinned cell (`!= 0`).
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Values, class RhsView, class Diagonal, class PinMask, class Flags>
struct PinRowsKernel {
    Values values;          ///< Matrix coefficients checked (and set to `1` on an isolated zero-diagonal cell).
    RhsView rhs;            ///< Owned-cell RHS whose pinned entry is zeroed.
    Diagonal diagonal;      ///< Owned-cell to matrix diagonal entry map.
    PinMask is_pinned;      ///< Cell mask marking the pinned owned or ghost cell.
    bool isolated_cell;     ///< True when the mesh contains a single isolated cell (`n_own == n_cells == 1, n_inner_faces == 0`).
    Flags flags;            ///< Diagnostics for the open assembly batch.

    /// @brief Checks `A(i, i)` and zeros `rhs(i)` for the pinned owned cell.
    /// @param i Owned cell index.
    /// @details Preserves `A(i, i) > 0`; on an isolated single-cell closed mesh where `A(0, 0) == 0`,
    /// replaces it with `1` so the pinned equation becomes `p' = 0`.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        if (is_pinned(i) == 0) return;
        using Value = typename Values::non_const_value_type;
        using RhsValue = typename RhsView::non_const_value_type;
        const std::size_t diag_slot = static_cast<std::size_t>(diagonal(i));
        if (diag_slot >= values.extent(0)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const Value diag = values(diag_slot);
        if (!Kokkos::isfinite(diag) || diag < Value{0}) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        if (diag == Value{0}) {
            if (!isolated_cell) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            values(diag_slot) = Value{1};
        }
        rhs(i) = RhsValue{0};
    }
};

} // namespace detail

/// @brief Symmetrically eliminates row and column `k` of a compatible pure-Neumann pressure system on device.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam System Duck-typed system view exposing writable `values`, writable `rhs`, and `entries`
///                with `owner_entries`, `neighbour_entries`, and `diagonal` (no `linalg` dependency).
/// @tparam PinMask Readable rank-one integral view of length `>= n_cells` marking the pinned owned or ghost cell.
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @param mesh Borrowed device mesh with `faces_grouped == true` and `MeshData::FaceCells`.
/// @param system Assembled SPD pressure-correction matrix slice and RHS (call compatibility check BEFORE this!).
/// @param is_pinned Device mask from `build_pin_mask_from_halo()` or `build_pin_mask_from_gids()`.
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @details Zeroes all off-diagonal entries in row `k` and column `k` (including ghost columns on neighbor ranks)
/// using atomic stores so multi-face cell pairs sharing a CSR slot stay race-free, sets `rhs(k) = 0`, and preserves
/// the existing positive diagonal `A(k, k)` to maintain scaling and strict SPD structure for CG + AMG. On an
/// isolated single-cell closed mesh where `DiffusionOperator` assembles `0 * p' = 0`, sets `A(0, 0) = 1` so the
/// pinned equation becomes `p' = 0`. Assumes a single connected mesh domain and zero host downloads.
template<class Space, class System, class PinMask, class Status>
void pin_pressure_system_async(mesh::device::MeshView<Space> mesh, System system,
                               PinMask is_pinned, Status& status) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using FaceRange = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using RowRange = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(Kokkos::is_view<PinMask>::value && PinMask::rank == 1);
    static_assert(std::is_integral_v<typename PinMask::non_const_value_type>,
                  "Incompressible pressure pin: pin mask must have an integral element type");
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible pressure pin: mesh memory space is not accessible from execution space");
    static_assert(Kokkos::SpaceAccessibility<Exec, typename PinMask::memory_space>::accessible,
                  "Incompressible pressure pin: pin mask memory space is not accessible from execution space");
    static_assert(Kokkos::SpaceAccessibility<Exec, typename decltype(system.entries.diagonal)::memory_space>::accessible &&
                  Kokkos::SpaceAccessibility<Exec, typename decltype(system.entries.owner_entries)::memory_space>::accessible &&
                  Kokkos::SpaceAccessibility<Exec, typename decltype(system.entries.neighbour_entries)::memory_space>::accessible,
                  "Incompressible pressure pin: entry map is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(mesh.sizes.faces_grouped && mesh.sizes.n_own >= 0 && mesh.sizes.n_cells >= mesh.sizes.n_own &&
                         mesh.sizes.n_internal_faces >= 0 &&
                         mesh.sizes.n_internal_faces <= mesh.sizes.n_inner_faces &&
                         mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                         mesh.has(mesh::device::MeshData::FaceCells),
                     "Incompressible pressure pin: attach grouped face connectivity");
        const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        const auto inner = static_cast<std::size_t>(mesh.sizes.n_inner_faces);
        const auto internal = static_cast<std::size_t>(mesh.sizes.n_internal_faces);
        transport::detail::validate_output<Exec>(system.values, system.values.extent(0));
        transport::detail::validate_output<Exec>(system.rhs, owned);
        transport::detail::validate_view<Exec>(is_pinned, cells);
        mpi::require(system.rhs.extent(0) == owned &&
                         system.entries.diagonal.extent(0) == owned &&
                         system.entries.owner_entries.extent(0) == inner &&
                         system.entries.neighbour_entries.extent(0) == internal,
                     "Incompressible pressure pin: incompatible system slice/entry map");
        if (owned == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        if (mesh.sizes.n_inner_faces > 0) {
            Kokkos::parallel_for("incompressible/pin_pressure_faces",
                FaceRange(exec, 0, mesh.sizes.n_inner_faces),
                detail::PinFacesKernel<Space, decltype(system.values),
                                       decltype(system.entries.owner_entries),
                                       decltype(system.entries.neighbour_entries),
                                       PinMask, Flags>{
                    mesh, system.values, system.entries.owner_entries,
                    system.entries.neighbour_entries, is_pinned, flags});
        }
        const bool isolated_cell =
            (mesh.sizes.n_own == 1 && mesh.sizes.n_cells == 1 && mesh.sizes.n_inner_faces == 0);
        Kokkos::parallel_for("incompressible/pin_pressure_rows",
            RowRange(exec, 0, owned),
            detail::PinRowsKernel<decltype(system.values), decltype(system.rhs),
                                  decltype(system.entries.diagonal), PinMask, Flags>{
                system.values, system.rhs, system.entries.diagonal, is_pinned, isolated_cell, flags});
    });
}

} // namespace krona::transport::incompressible
