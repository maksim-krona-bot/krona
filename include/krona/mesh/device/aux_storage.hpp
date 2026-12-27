#pragma once

#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/mesh/device/detail/array_transfer.hpp>

namespace krona::mesh::device {

/// @brief Makes precomputed adjacency tables available to Kokkos kernels.
/// @tparam Exec Kokkos execution space used for allocations and uploads. `Exec::memory_space`
/// decides whether arrays are borrowed or copied. Defaults to `execution::ExecutionSpace`.
/// @details Borrows host vectors directly in `Kokkos::HostSpace` and owns copies in all other
/// memory spaces.
template <class Exec = execution::ExecutionSpace>
class AuxConnectivityStorage {
public:
    using memory_space = typename Exec::memory_space;                               ///< Memory space where attached arrays reside.
    using buffer_type = detail::AuxConnectivityArrays<memory_space, true>;          ///< Managed buffer bundle (empty on `Kokkos::HostSpace`).
    using view_type = AuxConnectivityView<memory_space>;                            ///< Non-owning read-only descriptor returned by `view()`.
    static constexpr bool borrows_host = detail::ArrayTransfer<Exec>::borrows_host; ///< True when views alias `host::MeshAuxConnectivity` directly.

    /// @brief Attaches every connectivity group marked ready in the source cache.
    /// @param source Precomputed host connectivity cache. Borrowed vectors must outlive their users.
    /// @param exec Execution-space instance used for uploads, which finish before return.
    explicit AuxConnectivityStorage(const host::MeshAuxConnectivity& source, Exec exec = {})
        : AuxConnectivityStorage(source, source.active_mask, exec) {}

    /// @brief Attaches a selected subset of precomputed connectivity groups.
    /// @param source Precomputed host connectivity cache. Borrowed vectors must outlive their users.
    /// @param requested Connectivity groups to attach; each must be present in `source.active_mask`.
    /// @param exec Execution-space instance used for uploads, which finish before return.
    /// @details Failures pass through `mpi::guarded`, and queued copies are drained before unwinding.
    AuxConnectivityStorage(const host::MeshAuxConnectivity& source, AuxConnType requested, Exec exec = {}) {
        mpi::guarded([&] {
            validate(source, requested);
            view_.active_mask = requested;
            view_.n_faces = source.n_faces;
            view_.n_cells_own = source.n_cells_own;
            view_.n_nodes_own = source.n_nodes_own;
            // Retain all source and destination arrays until queued uploads finish.
            try {
                if (has(requested, AuxConnType::CellFaces)) {
                    detail::ArrayTransfer<Exec>::attach(view_.cell_faces_offsets, buffers_.cell_faces_offsets,
                                                        source.cell_faces_offsets,
                                                        "mesh/aux/cell_faces_offsets", exec);
                    detail::ArrayTransfer<Exec>::attach(view_.cell_faces, buffers_.cell_faces,
                                                        source.cell_faces, "mesh/aux/cell_faces", exec);
                }
                if (has(requested, AuxConnType::CellCellsByFace)) {
                    detail::ArrayTransfer<Exec>::attach(
                        view_.cell_cells_face_offsets, buffers_.cell_cells_face_offsets,
                        source.cell_cells_face_offsets, "mesh/aux/cell_cells_face_offsets", exec);
                    detail::ArrayTransfer<Exec>::attach(view_.cell_cells_face, buffers_.cell_cells_face,
                                                        source.cell_cells_face, "mesh/aux/cell_cells_face",
                                                        exec);
                }
                if (has(requested, AuxConnType::NodeCells)) {
                    detail::ArrayTransfer<Exec>::attach(view_.node_cells_offsets, buffers_.node_cells_offsets,
                                                        source.node_cells_offsets,
                                                        "mesh/aux/node_cells_offsets", exec);
                    detail::ArrayTransfer<Exec>::attach(view_.node_cells, buffers_.node_cells,
                                                        source.node_cells, "mesh/aux/node_cells", exec);
                }
                if (has(requested, AuxConnType::NodeFaces)) {
                    detail::ArrayTransfer<Exec>::attach(view_.node_faces_offsets, buffers_.node_faces_offsets,
                                                        source.node_faces_offsets,
                                                        "mesh/aux/node_faces_offsets", exec);
                    detail::ArrayTransfer<Exec>::attach(view_.node_faces, buffers_.node_faces,
                                                        source.node_faces, "mesh/aux/node_faces", exec);
                }
                if (has(requested, AuxConnType::CellCellsByNode)) {
                    detail::ArrayTransfer<Exec>::attach(
                        view_.cell_cells_node_offsets, buffers_.cell_cells_node_offsets,
                        source.cell_cells_node_offsets, "mesh/aux/cell_cells_node_offsets", exec);
                    detail::ArrayTransfer<Exec>::attach(view_.cell_cells_node, buffers_.cell_cells_node,
                                                        source.cell_cells_node, "mesh/aux/cell_cells_node",
                                                        exec);
                }
                detail::ArrayTransfer<Exec>::finish(exec);
            } catch (...) {
                // Drain queued copies before owned buffers are released during unwinding.
                detail::ArrayTransfer<Exec>::finish(exec);
                throw;
            }
        });
    }

    // Reject temporary host caches (which would dangle on HostSpace) and forbid copy/move.
    AuxConnectivityStorage(host::MeshAuxConnectivity&&, Exec = {}) = delete;
    AuxConnectivityStorage(const host::MeshAuxConnectivity&&, Exec = {}) = delete;
    AuxConnectivityStorage(host::MeshAuxConnectivity&&, AuxConnType, Exec = {}) = delete;
    AuxConnectivityStorage(const host::MeshAuxConnectivity&&, AuxConnType, Exec = {}) = delete;
    AuxConnectivityStorage(const AuxConnectivityStorage&) = delete;
    AuxConnectivityStorage& operator=(const AuxConnectivityStorage&) = delete;
    AuxConnectivityStorage(AuxConnectivityStorage&&) = delete;
    AuxConnectivityStorage& operator=(AuxConnectivityStorage&&) = delete;

    /// @brief Returns a non-owning read-only descriptor for the attached connectivity arrays.
    /// @return Copy of the descriptor; this storage object and any borrowed vectors must stay alive.
    [[nodiscard]] view_type view() const& noexcept { return view_; }
    view_type view() const&& = delete;

private:
    // Owned buffers stay empty on HostSpace, where view_ aliases source vectors directly.
    buffer_type buffers_; ///< Managed device buffers holding copied connectivity arrays.
    view_type view_;      ///< Read-only descriptor exposed to kernels via `view()`.

    /// @brief Checks whether a connectivity bitmask contains every requested flag.
    /// @param mask Available connectivity flags.
    /// @param flags Required connectivity flags.
    /// @return True when all bits in `flags` are set in `mask`.
    [[nodiscard]] static bool has(AuxConnType mask, AuxConnType flags) noexcept {
        const std::uint64_t bits = static_cast<std::uint64_t>(flags);
        return (static_cast<std::uint64_t>(mask) & bits) == bits;
    }

    /// @brief Checks Kokkos readiness, flag validity, counts, and selected CSR shapes before attaching.
    /// @param source Host connectivity cache being attached.
    /// @param requested Subset of groups requested by the caller.
    static void validate(const host::MeshAuxConnectivity& source, AuxConnType requested) {
        execution::require_kokkos();
        mpi::require(
            (static_cast<std::uint64_t>(requested) & ~static_cast<std::uint64_t>(AuxConnType::All)) == 0,
            "AuxConnectivityStorage: unknown flags");
        mpi::require(has(source.active_mask, requested),
                     "AuxConnectivityStorage: requested data is not ready");
        if (requested == AuxConnType::None)
            return;
        mpi::require(source.n_cells_own >= 0 && source.n_nodes_own >= 0 && source.n_faces >= 0,
                     "AuxConnectivityStorage: invalid counts");
        if (has(requested, AuxConnType::CellFaces))
            mpi::require_csr(source.cell_faces_offsets, source.cell_faces,
                             static_cast<std::size_t>(source.n_cells_own), "cell_faces_offsets");
        if (has(requested, AuxConnType::CellCellsByFace))
            mpi::require_csr(source.cell_cells_face_offsets, source.cell_cells_face,
                             static_cast<std::size_t>(source.n_cells_own), "cell_cells_face_offsets");
        if (has(requested, AuxConnType::NodeCells))
            mpi::require_csr(source.node_cells_offsets, source.node_cells,
                             static_cast<std::size_t>(source.n_nodes_own), "node_cells_offsets");
        if (has(requested, AuxConnType::NodeFaces))
            mpi::require_csr(source.node_faces_offsets, source.node_faces,
                             static_cast<std::size_t>(source.n_nodes_own), "node_faces_offsets");
        if (has(requested, AuxConnType::CellCellsByNode))
            mpi::require_csr(source.cell_cells_node_offsets, source.cell_cells_node,
                             static_cast<std::size_t>(source.n_cells_own), "cell_cells_node_offsets");
    }
};

/// @brief Makes precomputed face metrics, wall distances, and cell moments available to Kokkos kernels.
/// @tparam Exec Kokkos execution space used for allocations and uploads. `Exec::memory_space`
/// decides whether arrays are borrowed or copied. Defaults to `execution::ExecutionSpace`.
/// @details Borrows host vectors directly in `Kokkos::HostSpace` and owns copies in all other
/// memory spaces.
template <class Exec = execution::ExecutionSpace>
class AuxGeometryStorage {
public:
    using memory_space = typename Exec::memory_space;                               ///< Memory space where attached arrays reside.
    using buffer_type = detail::AuxGeometryArrays<memory_space, true>;              ///< Managed buffer bundle (empty on `Kokkos::HostSpace`).
    using view_type = AuxGeometryView<memory_space>;                                ///< Non-owning read-only descriptor returned by `view()`.
    static constexpr bool borrows_host = detail::ArrayTransfer<Exec>::borrows_host; ///< True when views alias `host::MeshAuxGeometry` directly.

    /// @brief Attaches every geometry group marked ready in the source cache.
    /// @param source Precomputed host geometry cache. Borrowed vectors must outlive their users.
    /// @param exec Execution-space instance used for uploads, which finish before return.
    explicit AuxGeometryStorage(const host::MeshAuxGeometry& source, Exec exec = {})
        : AuxGeometryStorage(source, source.active_mask, exec) {}

    /// @brief Attaches a selected subset of precomputed geometry groups.
    /// @param source Precomputed host geometry cache. Borrowed vectors must outlive their users.
    /// @param requested Geometry groups to attach; each must be present in `source.active_mask`.
    /// @param exec Execution-space instance used for uploads, which finish before return.
    /// @details Failures pass through `mpi::guarded`, and queued copies are drained before unwinding.
    AuxGeometryStorage(const host::MeshAuxGeometry& source, AuxGeomType requested, Exec exec = {}) {
        mpi::guarded([&] {
            validate(source, requested);
            view_.active_mask = requested;
            view_.n_faces = source.n_faces;
            view_.n_cells = source.n_cells;
            // Retain all source and destination arrays until queued uploads finish.
            try {
                if (has(requested, AuxGeomType::FaceCellDistance)) {
                    detail::ArrayTransfer<Exec>::attach(view_.face_cell_dist, buffers_.face_cell_dist,
                                                        source.face_cell_dist, "mesh/aux/face_cell_dist",
                                                        exec);
                }
                if (has(requested, AuxGeomType::FaceCellDistanceVector)) {
                    detail::ArrayTransfer<Exec>::attach(view_.face_cell_dist_x, buffers_.face_cell_dist_x,
                                                        source.face_cell_dist_x, "mesh/aux/face_cell_dist_x",
                                                        exec);
                    detail::ArrayTransfer<Exec>::attach(view_.face_cell_dist_y, buffers_.face_cell_dist_y,
                                                        source.face_cell_dist_y, "mesh/aux/face_cell_dist_y",
                                                        exec);
                    detail::ArrayTransfer<Exec>::attach(view_.face_cell_dist_z, buffers_.face_cell_dist_z,
                                                        source.face_cell_dist_z, "mesh/aux/face_cell_dist_z",
                                                        exec);
                }
                if (has(requested, AuxGeomType::FaceCellDistanceInv)) {
                    detail::ArrayTransfer<Exec>::attach(view_.face_cell_dist_inv, buffers_.face_cell_dist_inv,
                                                        source.face_cell_dist_inv,
                                                        "mesh/aux/face_cell_dist_inv", exec);
                }
                if (has(requested, AuxGeomType::FaceInterpolationWeights)) {
                    detail::ArrayTransfer<Exec>::attach(view_.face_interp_weight, buffers_.face_interp_weight,
                                                        source.face_interp_weight,
                                                        "mesh/aux/face_interp_weight", exec);
                }
                if (has(requested, AuxGeomType::FaceNonOrthogonalityVector)) {
                    detail::ArrayTransfer<Exec>::attach(view_.face_non_ortho_x, buffers_.face_non_ortho_x,
                                                        source.face_non_ortho_x, "mesh/aux/face_non_ortho_x",
                                                        exec);
                    detail::ArrayTransfer<Exec>::attach(view_.face_non_ortho_y, buffers_.face_non_ortho_y,
                                                        source.face_non_ortho_y, "mesh/aux/face_non_ortho_y",
                                                        exec);
                    detail::ArrayTransfer<Exec>::attach(view_.face_non_ortho_z, buffers_.face_non_ortho_z,
                                                        source.face_non_ortho_z, "mesh/aux/face_non_ortho_z",
                                                        exec);
                }
                if (has(requested, AuxGeomType::FaceNormalDistance)) {
                    detail::ArrayTransfer<Exec>::attach(view_.face_normal_dist, buffers_.face_normal_dist,
                                                        source.face_normal_dist, "mesh/aux/face_normal_dist",
                                                        exec);
                }
                if (has(requested, AuxGeomType::FaceNormalDistanceInv)) {
                    detail::ArrayTransfer<Exec>::attach(
                        view_.face_normal_dist_inv, buffers_.face_normal_dist_inv,
                        source.face_normal_dist_inv, "mesh/aux/face_normal_dist_inv", exec);
                }
                if (has(requested, AuxGeomType::FaceAreaOverNormalDistance)) {
                    detail::ArrayTransfer<Exec>::attach(
                        view_.face_area_over_normal_dist, buffers_.face_area_over_normal_dist,
                        source.face_area_over_normal_dist, "mesh/aux/face_area_over_normal_dist", exec);
                }
                if (has(requested, AuxGeomType::WallDistance)) {
                    detail::ArrayTransfer<Exec>::attach(view_.cell_wall_dist, buffers_.cell_wall_dist,
                                                        source.cell_wall_dist, "mesh/aux/cell_wall_dist",
                                                        exec);
                }
                if (has(requested, AuxGeomType::CellSecondMoments)) {
                    detail::ArrayTransfer<Exec>::attach(view_.cell_second_moments, buffers_.cell_second_moments,
                                                        source.cell_second_moments, "mesh/aux/cell_second_moments",
                                                        exec);
                }
                detail::ArrayTransfer<Exec>::finish(exec);
            } catch (...) {
                // Drain queued copies before owned buffers are released during unwinding.
                detail::ArrayTransfer<Exec>::finish(exec);
                throw;
            }
        });
    }

    // Reject temporary host caches (which would dangle on HostSpace) and forbid copy/move.
    AuxGeometryStorage(host::MeshAuxGeometry&&, Exec = {}) = delete;
    AuxGeometryStorage(const host::MeshAuxGeometry&&, Exec = {}) = delete;
    AuxGeometryStorage(host::MeshAuxGeometry&&, AuxGeomType, Exec = {}) = delete;
    AuxGeometryStorage(const host::MeshAuxGeometry&&, AuxGeomType, Exec = {}) = delete;
    AuxGeometryStorage(const AuxGeometryStorage&) = delete;
    AuxGeometryStorage& operator=(const AuxGeometryStorage&) = delete;
    AuxGeometryStorage(AuxGeometryStorage&&) = delete;
    AuxGeometryStorage& operator=(AuxGeometryStorage&&) = delete;

    /// @brief Returns a non-owning read-only descriptor for the attached geometry arrays.
    /// @return Copy of the descriptor; this storage object and any borrowed vectors must stay alive.
    [[nodiscard]] view_type view() const& noexcept { return view_; }
    view_type view() const&& = delete;

private:
    // Owned buffers stay empty on HostSpace, where view_ aliases source vectors directly.
    buffer_type buffers_; ///< Managed device buffers holding copied geometry arrays.
    view_type view_;      ///< Read-only descriptor exposed to kernels via `view()`.

    /// @brief Checks whether a geometry bitmask contains every requested flag.
    /// @param mask Available geometry flags.
    /// @param flags Required geometry flags.
    /// @return True when all bits in `flags` are set in `mask`.
    [[nodiscard]] static bool has(AuxGeomType mask, AuxGeomType flags) noexcept {
        const std::uint64_t bits = static_cast<std::uint64_t>(flags);
        return (static_cast<std::uint64_t>(mask) & bits) == bits;
    }

    /// @brief Checks Kokkos readiness, flag validity, counts, and selected array sizes before attaching.
    /// @param source Host geometry cache being attached.
    /// @param requested Subset of groups requested by the caller.
    static void validate(const host::MeshAuxGeometry& source, AuxGeomType requested) {
        execution::require_kokkos();
        mpi::require(
            (static_cast<std::uint64_t>(requested) & ~static_cast<std::uint64_t>(AuxGeomType::All)) == 0,
            "AuxGeometryStorage: unknown flags");
        mpi::require(has(source.active_mask, requested), "AuxGeometryStorage: requested data is not ready");
        if (requested == AuxGeomType::None)
            return;
        mpi::require(source.n_faces >= 0 && source.n_cells >= 0, "AuxGeometryStorage: invalid counts");
        const auto faces = static_cast<std::size_t>(source.n_faces);
        const auto cells = static_cast<std::size_t>(source.n_cells);
        if (has(requested, AuxGeomType::FaceCellDistance)) {
            mpi::require_size(source.face_cell_dist, faces, "face_cell_dist");
        }
        if (has(requested, AuxGeomType::FaceCellDistanceVector)) {
            mpi::require_size(source.face_cell_dist_x, faces, "face_cell_dist_x");
            mpi::require_size(source.face_cell_dist_y, faces, "face_cell_dist_y");
            mpi::require_size(source.face_cell_dist_z, faces, "face_cell_dist_z");
        }
        if (has(requested, AuxGeomType::FaceCellDistanceInv)) {
            mpi::require_size(source.face_cell_dist_inv, faces, "face_cell_dist_inv");
        }
        if (has(requested, AuxGeomType::FaceInterpolationWeights)) {
            mpi::require_size(source.face_interp_weight, faces, "face_interp_weight");
        }
        if (has(requested, AuxGeomType::FaceNonOrthogonalityVector)) {
            mpi::require_size(source.face_non_ortho_x, faces, "face_non_ortho_x");
            mpi::require_size(source.face_non_ortho_y, faces, "face_non_ortho_y");
            mpi::require_size(source.face_non_ortho_z, faces, "face_non_ortho_z");
        }
        if (has(requested, AuxGeomType::FaceNormalDistance)) {
            mpi::require_size(source.face_normal_dist, faces, "face_normal_dist");
        }
        if (has(requested, AuxGeomType::FaceNormalDistanceInv)) {
            mpi::require_size(source.face_normal_dist_inv, faces, "face_normal_dist_inv");
        }
        if (has(requested, AuxGeomType::FaceAreaOverNormalDistance)) {
            mpi::require_size(source.face_area_over_normal_dist, faces, "face_area_over_normal_dist");
        }
        if (has(requested, AuxGeomType::WallDistance)) {
            mpi::require_size(source.cell_wall_dist, cells, "cell_wall_dist");
        }
        if (has(requested, AuxGeomType::CellSecondMoments)) {
            mpi::require_size(source.cell_second_moments, cells, "cell_second_moments");
        }
    }
};

} // namespace krona::mesh::device
