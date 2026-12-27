#pragma once

#include <krona/mesh/device/detail/array_transfer.hpp>
#include <krona/mesh/host/halo_plan.hpp>
#include <krona/mesh/host/mesh_part.hpp>

#include <vector>

namespace krona::mesh::device {

/// @brief Options controlling which base mesh groups `MeshStorage` attaches.
struct MeshOptions {
    MeshData data = MeshData::FiniteVolume; ///< Bitmask of base mesh groups to attach (defaults to finite-volume preset).
};

/// @brief Makes selected host mesh arrays available to Kokkos kernels.
/// @tparam Exec Kokkos execution space used for allocations and uploads. `Exec::memory_space`
/// decides whether arrays are borrowed or copied. Defaults to `execution::ExecutionSpace`.
/// @details Borrows host vectors directly in `Kokkos::HostSpace` and owns copies in all other
/// memory spaces. Keep this object alive (and borrowed host vectors stable) until every kernel
/// and halo user finishes.
template <class Exec = execution::ExecutionSpace>
class MeshStorage {
public:
    using memory_space = typename Exec::memory_space;                               ///< Memory space where attached arrays reside.
    using buffer_type = detail::MeshArrays<memory_space, true>;                     ///< Managed buffer bundle (empty on `Kokkos::HostSpace`).
    using view_type = MeshView<memory_space>;                                       ///< Non-owning read-only descriptor returned by `view()`.
    static constexpr bool borrows_host = detail::ArrayTransfer<Exec>::borrows_host; ///< True when views alias `host::MeshPart` vectors directly.

    /// @brief Attaches the selected mesh arrays and completes any device uploads before returning.
    /// @param mesh Validated host mesh containing every requested group. When borrowing host
    /// memory, its vectors must remain alive at stable addresses while views are in use.
    /// @param options Base mesh groups to attach. Defaults to `MeshData::FiniteVolume`.
    /// @param exec Execution-space instance used for device allocations and upload copies.
    /// @details Failures pass through `mpi::guarded`, and queued copies are drained during
    /// unwinding before managed buffers are destroyed.
    explicit MeshStorage(const host::MeshPart& mesh, MeshOptions options = {}, Exec exec = {}) {
        mpi::guarded([&] {
            const auto selected = options.data;
            validate(mesh, selected);
            view_.active_mask = selected;
            view_.sizes = {mesh.n_own,   mesh.n_cells,          mesh.n_nodes_own,   mesh.n_nodes,
                           mesh.n_faces, mesh.n_internal_faces, mesh.n_inner_faces, mesh.faces_grouped};

            // Retain all source and destination arrays until queued uploads finish.
            try {
                if (has(selected, MeshData::FaceCells)) {
                    attach(view_.connectivity.face_owner, buffers_.connectivity.face_owner, mesh.face_owner,
                           "mesh/face_owner", exec);
                    attach(view_.connectivity.face_neigh, buffers_.connectivity.face_neigh, mesh.face_neigh,
                           "mesh/face_neigh", exec);
                }
                if (has(selected, MeshData::CellGeometry)) {
                    attach(view_.geometry.cell_centroid_x, buffers_.geometry.cell_centroid_x,
                           mesh.cell_centroid_x, "mesh/cell_centroid_x", exec);
                    attach(view_.geometry.cell_centroid_y, buffers_.geometry.cell_centroid_y,
                           mesh.cell_centroid_y, "mesh/cell_centroid_y", exec);
                    attach(view_.geometry.cell_centroid_z, buffers_.geometry.cell_centroid_z,
                           mesh.cell_centroid_z, "mesh/cell_centroid_z", exec);
                    attach(view_.geometry.cell_volume, buffers_.geometry.cell_volume, mesh.cell_volume,
                           "mesh/cell_volume", exec);
                }
                if (has(selected, MeshData::FaceGeometry)) {
                    attach(view_.geometry.face_centroid_x, buffers_.geometry.face_centroid_x,
                           mesh.face_centroid_x, "mesh/face_centroid_x", exec);
                    attach(view_.geometry.face_centroid_y, buffers_.geometry.face_centroid_y,
                           mesh.face_centroid_y, "mesh/face_centroid_y", exec);
                    attach(view_.geometry.face_centroid_z, buffers_.geometry.face_centroid_z,
                           mesh.face_centroid_z, "mesh/face_centroid_z", exec);
                    attach(view_.geometry.face_normal_x, buffers_.geometry.face_normal_x, mesh.face_normal_x,
                           "mesh/face_normal_x", exec);
                    attach(view_.geometry.face_normal_y, buffers_.geometry.face_normal_y, mesh.face_normal_y,
                           "mesh/face_normal_y", exec);
                    attach(view_.geometry.face_normal_z, buffers_.geometry.face_normal_z, mesh.face_normal_z,
                           "mesh/face_normal_z", exec);
                    attach(view_.geometry.face_area, buffers_.geometry.face_area, mesh.face_area,
                           "mesh/face_area", exec);
                }
                if (has(selected, MeshData::Halo)) {
                    attach_halo_plan(mesh);
                    attach(view_.halo.send_owned_local, buffers_.halo.send_owned_local, mesh.send_owned_local,
                           "mesh/send_owned_local", exec);
                    attach(view_.halo.recv_ghost_local, buffers_.halo.recv_ghost_local, mesh.recv_ghost_local,
                           "mesh/recv_ghost_local", exec);
                }
                if (has(selected, MeshData::CellNodes)) {
                    attach(view_.connectivity.cell_type, buffers_.connectivity.cell_type, mesh.cell_type,
                           "mesh/cell_type", exec);
                    attach(view_.connectivity.cell_nodes_offsets, buffers_.connectivity.cell_nodes_offsets,
                           mesh.cell_nodes_offsets, "mesh/cell_nodes_offsets", exec);
                    attach(view_.connectivity.cell_nodes, buffers_.connectivity.cell_nodes, mesh.cell_nodes,
                           "mesh/cell_nodes", exec);
                }
                if (has(selected, MeshData::NodeCoordinates)) {
                    attach(view_.geometry.node_x, buffers_.geometry.node_x, mesh.node_x, "mesh/node_x", exec);
                    attach(view_.geometry.node_y, buffers_.geometry.node_y, mesh.node_y, "mesh/node_y", exec);
                    attach(view_.geometry.node_z, buffers_.geometry.node_z, mesh.node_z, "mesh/node_z", exec);
                }
                if (has(selected, MeshData::FaceNodes)) {
                    attach(view_.connectivity.face_type, buffers_.connectivity.face_type, mesh.face_type,
                           "mesh/face_type", exec);
                    attach(view_.connectivity.face_local_index, buffers_.connectivity.face_local_index,
                           mesh.face_local_index, "mesh/face_local_index", exec);
                    attach(view_.connectivity.face_nodes_offsets, buffers_.connectivity.face_nodes_offsets,
                           mesh.face_nodes_offsets, "mesh/face_nodes_offsets", exec);
                    attach(view_.connectivity.face_nodes, buffers_.connectivity.face_nodes, mesh.face_nodes,
                           "mesh/face_nodes", exec);
                }

                detail::ArrayTransfer<Exec>::finish(exec);
            } catch (...) {
                // Keep queued copies from outliving their buffers during unwinding.
                detail::ArrayTransfer<Exec>::finish(exec);
                throw;
            }
        });
    }

    // Reject temporary host meshes (which would dangle on HostSpace) and forbid copy/move.
    MeshStorage(host::MeshPart&&, MeshOptions = {}, Exec = {}) = delete;
    MeshStorage(const host::MeshPart&&, MeshOptions = {}, Exec = {}) = delete;
    MeshStorage(const MeshStorage&) = delete;
    MeshStorage& operator=(const MeshStorage&) = delete;
    MeshStorage(MeshStorage&&) = delete;
    MeshStorage& operator=(MeshStorage&&) = delete;

    /// @brief Returns a non-owning read-only descriptor for the attached mesh arrays.
    /// @return Copy of the descriptor; this storage object and any borrowed vectors must stay alive.
    [[nodiscard]] view_type view() const& noexcept { return view_; }
    view_type view() const&& = delete;

    /// @brief Returns host MPI halo metadata when `MeshData::Halo` was selected.
    /// @return Host-only peer ranks and CSR offsets; do not capture in GPU kernels.
    [[nodiscard]] host::HaloPlanView halo_plan() const& noexcept { return halo_plan_; }
    host::HaloPlanView halo_plan() const&& = delete;

private:
    // Owned buffers stay empty on HostSpace, where view_ aliases host::MeshPart vectors directly.
    buffer_type buffers_;                                            ///< Managed device buffers holding copied base mesh arrays.
    view_type view_;                                                 ///< Read-only descriptor exposed to kernels via `view()`.
    // Host halo metadata stays empty on HostSpace; device storage keeps an independent copy.
    std::vector<int> halo_peers_;                                    ///< Owned copy of peer MPI ranks when not borrowing host memory.
    std::vector<std::size_t> halo_send_offsets_, halo_recv_offsets_; ///< Owned copies of peer send/receive CSR offsets on device storage.
    host::HaloPlanView halo_plan_;                                   ///< Host-only span view exposed via `halo_plan()`.

    /// @brief Borrows CPU halo metadata directly or copies it into owned host vectors for device storage.
    /// @param mesh Host mesh providing peer ranks and send/receive CSR offsets.
    void attach_halo_plan(const host::MeshPart& mesh) {
        if constexpr (borrows_host) {
            halo_plan_ = {mesh.nb_ranks, mesh.send_offsets, mesh.recv_offsets};
        } else {
            halo_peers_ = mesh.nb_ranks;
            halo_send_offsets_ = mesh.send_offsets;
            halo_recv_offsets_ = mesh.recv_offsets;
            halo_plan_ = {halo_peers_, halo_send_offsets_, halo_recv_offsets_};
        }
    }

    /// @brief Borrows or uploads one selected host vector through `detail::ArrayTransfer`.
    /// @tparam T Element type of the host vector and destination views.
    /// @param view Read-only unmanaged view updated to reference the attached array.
    /// @param buffer Managed device buffer populated outside `Kokkos::HostSpace`.
    /// @param source Host source vector to borrow or copy.
    /// @param label Allocation label passed to Kokkos for device buffers.
    /// @param exec Execution-space instance used for allocation and upload.
    template <class T>
    static void attach(detail::MeshArray<T, memory_space, false>& view,
                       detail::MeshArray<T, memory_space, true>& buffer, const std::vector<T>& source,
                       const char* label, const Exec& exec) {
        detail::ArrayTransfer<Exec>::attach(view, buffer, source, label, exec);
    }

    /// @brief Checks whether a base mesh bitmask contains every requested flag.
    /// @param mask Available mesh groups.
    /// @param flags Required mesh groups.
    /// @return True when all bits in `flags` are set in `mask`.
    [[nodiscard]] static bool has(MeshData mask, MeshData flags) noexcept {
        const std::uint64_t bits = static_cast<std::uint64_t>(flags);
        return (static_cast<std::uint64_t>(mask) & bits) == bits;
    }

    /// @brief Checks Kokkos readiness, flag validity, counts, and host vector shapes before attaching.
    /// @param m Host mesh part being attached.
    /// @param selected Base mesh groups requested in `MeshOptions::data`.
    /// @details Content-level checks on the resulting device views live in `validation.hpp`.
    static void validate(const host::MeshPart& m, MeshData selected) {
        execution::require_kokkos();
        mpi::require((static_cast<std::uint64_t>(selected) & ~static_cast<std::uint64_t>(MeshData::All)) == 0,
                     "MeshStorage: unknown data flags");
        mpi::require(m.n_own >= 0 && m.n_cells >= m.n_own && m.n_nodes_own >= 0 &&
                         m.n_nodes >= m.n_nodes_own && m.n_faces >= 0,
                     "MeshStorage: invalid cell/node/face counts");
        if (m.faces_grouped)
            mpi::require(m.n_internal_faces >= 0 && m.n_inner_faces >= m.n_internal_faces &&
                             m.n_faces >= m.n_inner_faces,
                         "MeshStorage: invalid grouped face ranges");
        const std::size_t cells = static_cast<std::size_t>(m.n_cells);
        const std::size_t faces = static_cast<std::size_t>(m.n_faces);
        const std::size_t nodes = static_cast<std::size_t>(m.n_nodes);
        if (has(selected, MeshData::FaceCells)) {
            mpi::require_size(m.face_owner, faces, "face_owner");
            mpi::require_size(m.face_neigh, faces, "face_neigh");
        }
        if (has(selected, MeshData::CellGeometry)) {
            mpi::require_size(m.cell_centroid_x, cells, "cell_centroid_x");
            mpi::require_size(m.cell_centroid_y, cells, "cell_centroid_y");
            mpi::require_size(m.cell_centroid_z, cells, "cell_centroid_z");
            mpi::require_size(m.cell_volume, cells, "cell_volume");
        }
        if (has(selected, MeshData::FaceGeometry)) {
            mpi::require_size(m.face_centroid_x, faces, "face_centroid_x");
            mpi::require_size(m.face_centroid_y, faces, "face_centroid_y");
            mpi::require_size(m.face_centroid_z, faces, "face_centroid_z");
            mpi::require_size(m.face_normal_x, faces, "face_normal_x");
            mpi::require_size(m.face_normal_y, faces, "face_normal_y");
            mpi::require_size(m.face_normal_z, faces, "face_normal_z");
            mpi::require_size(m.face_area, faces, "face_area");
        }
        if (has(selected, MeshData::Halo)) {
            mpi::require_size(m.send_offsets, m.nb_ranks.size() + 1, "send_offsets");
            mpi::require_size(m.recv_offsets, m.nb_ranks.size() + 1, "recv_offsets");
            mpi::require(m.send_offsets.front() == 0 && m.send_offsets.back() == m.send_owned_local.size() &&
                             m.recv_offsets.front() == 0 &&
                             m.recv_offsets.back() == m.recv_ghost_local.size(),
                         "MeshStorage: invalid halo CSR bounds");
            mpi::require(m.nprocs > 0 && m.rank >= 0 && m.rank < m.nprocs,
                         "MeshStorage: invalid halo rank metadata");
            int previous = -1;
            for (std::size_t peer = 0; peer < m.nb_ranks.size(); ++peer) {
                const int rank = m.nb_ranks[peer];
                mpi::require(rank > previous && rank < m.nprocs && rank != m.rank,
                             "MeshStorage: halo peers must be sorted, unique and valid");
                mpi::require(m.send_offsets[peer] <= m.send_offsets[peer + 1] &&
                                 m.recv_offsets[peer] <= m.recv_offsets[peer + 1],
                             "MeshStorage: halo offsets must be nondecreasing");
                previous = rank;
            }
        }
        if (has(selected, MeshData::CellNodes)) {
            mpi::require_size(m.cell_type, cells, "cell_type");
            mpi::require_csr(m.cell_nodes_offsets, m.cell_nodes, cells, "cell_nodes_offsets");
        }
        if (has(selected, MeshData::NodeCoordinates)) {
            mpi::require_size(m.node_x, nodes, "node_x");
            mpi::require_size(m.node_y, nodes, "node_y");
            mpi::require_size(m.node_z, nodes, "node_z");
        }
        if (has(selected, MeshData::FaceNodes)) {
            mpi::require_size(m.face_type, faces, "face_type");
            mpi::require_size(m.face_local_index, faces, "face_local_index");
            mpi::require_csr(m.face_nodes_offsets, m.face_nodes, faces, "face_nodes_offsets");
        }
    }
};

} // namespace krona::mesh::device
