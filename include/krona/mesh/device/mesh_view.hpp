#pragma once

#include <krona/execution/types.hpp>
#include <krona/mesh/types.hpp>
#include <krona/mesh/element.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace krona::mesh::device {

/// @brief Counts and local index ranges for this rank's mesh snapshot.
struct MeshSizes {
    // Cells: [0, n_own) are owned; [n_own, n_cells) are MPI ghosts.
    LocalIndex n_own = 0, n_cells = 0;                                   ///< Owned cell count and total local cell count (owned plus ghosts).

    // Nodes: [0, n_nodes_own) are used by owned cells; the rest are used only by ghost cells.
    LocalIndex n_nodes_own = 0, n_nodes = 0;                             ///< Owned-used node count and total local node count.

    // Every face owner is an owned cell; the neighbour is owned, ghost, or -1 at a boundary.
    // These ranges follow host::MeshPart and are valid only when faces_grouped is true:
    //   [0, n_internal_faces)              internal faces, between two owned cells
    //   [n_internal_faces, n_inner_faces)  interface faces, between an owned and a ghost cell
    //   [n_inner_faces, n_faces)           boundary faces, with no neighbour
    LocalIndex n_faces = 0, n_internal_faces = 0, n_inner_faces = 0;     ///< Total face count, internal face count, and end of interface faces.
    bool faces_grouped = false;                                          ///< True when faces are ordered into internal, interface, and boundary ranges.
};

/// @brief Independently selectable base mesh array groups; sizes are always present.
enum class MeshData : std::uint64_t {
    None = 0,                                                            ///< Sizes only, with no array groups attached.
    FaceCells = std::uint64_t{1} << 0,                                   ///< Face owner and neighbour cell IDs.
    CellNodes = std::uint64_t{1} << 1,                                   ///< Cell element types and cell-to-node CSR table.
    FaceNodes = std::uint64_t{1} << 2,                                   ///< Face types, owner-local facet indices, and face-to-node CSR table.
    NodeCoordinates = std::uint64_t{1} << 3,                             ///< Cartesian node coordinate arrays.
    CellGeometry = std::uint64_t{1} << 4,                                ///< Cell centroids and volumes (owned and ghost cells).
    FaceGeometry = std::uint64_t{1} << 5,                                ///< Face centroids, outward unit normals, and areas.
    Halo = std::uint64_t{1} << 6,                                        ///< Local send/receive halo cell maps (host plan lives on MeshStorage).
    Connectivity = FaceCells | CellNodes | FaceNodes,                    ///< All base connectivity tables combined.
    Geometry = CellGeometry | FaceGeometry,                              ///< Cell and face geometry arrays combined.
    FiniteVolume = FaceCells | Geometry | Halo,                          ///< Default finite-volume preset without node tables or coordinates.
    All = Connectivity | NodeCoordinates | Geometry | Halo               ///< Every base mesh array group.
};

/// @brief Combines two `MeshData` group masks with bitwise OR.
/// @param a First group mask.
/// @param b Second group mask.
/// @return Combined mask containing all flags from `a` and `b`.
[[nodiscard]] constexpr MeshData operator|(MeshData a, MeshData b) noexcept {
    return static_cast<MeshData>(static_cast<std::uint64_t>(a) | static_cast<std::uint64_t>(b));
}

namespace detail {

/// @brief Selects a writable owning buffer or a const unmanaged view for kernel access.
/// @tparam T Element type of the array, for example `LocalIndex` or `GeometryReal`.
/// @tparam Space Kokkos memory space where the array lives.
/// @tparam Owning True for a managed buffer owned by storage, false for a borrowed read-only view.
template <class T, class Space, bool Owning>
using MeshArray = Kokkos::View<std::conditional_t<Owning, T, const T>*, Space,
                               Kokkos::MemoryTraits<Owning ? 0 : Kokkos::Unmanaged>>;

/// @brief Groups optional cell, face, and node connectivity descriptors.
/// @tparam Space Kokkos memory space of the connectivity arrays.
/// @tparam Owning True for managed buffers, false for borrowed read-only views.
template <class Space, bool Owning>
struct ConnectivityArrays {
    // Face-to-cell links (MeshData::FaceCells).
    MeshArray<LocalIndex, Space, Owning> face_owner;             ///< Owned cell index for each local face (`extent == n_faces`).
    MeshArray<LocalIndex, Space, Owning> face_neigh;             ///< Neighbour cell index (owned or ghost), or `-1` on boundary faces (`extent == n_faces`).

    // Cell-to-node CSR table (MeshData::CellNodes).
    MeshArray<CellType, Space, Owning> cell_type;                ///< Element type for each local cell (`extent == n_cells`).
    MeshArray<std::size_t, Space, Owning> cell_nodes_offsets;    ///< CSR row offsets into `cell_nodes` (`extent == n_cells + 1`).
    MeshArray<LocalIndex, Space, Owning> cell_nodes;             ///< Flattened local node indices for each cell.

    // Face-to-node CSR table (MeshData::FaceNodes).
    MeshArray<CellType, Space, Owning> face_type;                ///< Facet element type for each local face (`extent == n_faces`).
    MeshArray<std::uint8_t, Space, Owning> face_local_index;     ///< Facet slot inside the owner cell (`extent == n_faces`).
    MeshArray<std::size_t, Space, Owning> face_nodes_offsets;    ///< CSR row offsets into `face_nodes` (`extent == n_faces + 1`).
    MeshArray<LocalIndex, Space, Owning> face_nodes;             ///< Flattened local node indices per face, oriented relative to the owner cell.
};

/// @brief Groups optional coordinate, centroid, normal, and measure descriptors.
/// @tparam Space Kokkos memory space of the geometry arrays.
/// @tparam Owning True for managed buffers, false for borrowed read-only views.
template <class Space, bool Owning>
struct GeometryArrays {
    // Node coordinates (MeshData::NodeCoordinates).
    MeshArray<GeometryReal, Space, Owning> node_x, node_y, node_z;                            ///< Cartesian node coordinates (owned-used and ghost-only nodes, `extent == n_nodes`).

    // Cell geometry (MeshData::CellGeometry).
    MeshArray<GeometryReal, Space, Owning> cell_centroid_x, cell_centroid_y, cell_centroid_z; ///< Cartesian cell centroids (owned and ghost cells, `extent == n_cells`).
    MeshArray<GeometryReal, Space, Owning> cell_volume;                                       ///< Positive cell volumes (owned and ghost cells, `extent == n_cells`).

    // Face geometry (MeshData::FaceGeometry).
    MeshArray<GeometryReal, Space, Owning> face_centroid_x, face_centroid_y, face_centroid_z; ///< Cartesian face centroids (`extent == n_faces`).
    MeshArray<GeometryReal, Space, Owning> face_normal_x, face_normal_y, face_normal_z;       ///< Unit face normals pointing outward from the owner cell (`extent == n_faces`).
    MeshArray<GeometryReal, Space, Owning> face_area;                                         ///< Positive face areas (`extent == n_faces`).
};

/// @brief Stores local halo cell gather/scatter maps in execution-space memory.
/// @tparam Space Kokkos memory space of the halo maps.
/// @tparam Owning True for managed buffers, false for borrowed read-only views.
/// @details Peer ranks and CSR offsets stay on the host in `host::HaloPlanView`.
template <class Space, bool Owning>
struct HaloArrays {
    MeshArray<LocalIndex, Space, Owning> send_owned_local; ///< Owned cell IDs packed in peer order for outgoing halo sends.
    MeshArray<LocalIndex, Space, Owning> recv_ghost_local; ///< Ghost cell IDs unpacked in peer order for incoming halo receives.
};

/// @brief Combines mesh sizes, readiness flags, and selected base array descriptors.
/// @tparam Space Kokkos memory space of the arrays.
/// @tparam Owning True for managed buffers owned by storage, false for borrowed read-only views.
template <class Space, bool Owning>
struct MeshArrays {
    using memory_space = Space;                        ///< Kokkos memory space holding the attached arrays.

    MeshSizes sizes;                                   ///< Local entity counts and grouped-face range bounds.
    MeshData active_mask = MeshData::None;             ///< Bitmask of groups currently attached in this descriptor.
    ConnectivityArrays<Space, Owning> connectivity;    ///< Optional cell, face, and node connectivity arrays.
    GeometryArrays<Space, Owning> geometry;            ///< Optional coordinate, centroid, normal, volume, and area arrays.
    HaloArrays<Space, Owning> halo;                    ///< Optional local halo send/receive cell maps.

    /// @brief Reports whether every requested base mesh group is attached.
    /// @param flags One or more `MeshData` flags combined with `|`.
    /// @return True when all bits in `flags` are present in `active_mask`.
    KOKKOS_INLINE_FUNCTION bool has(MeshData flags) const noexcept {
        const std::uint64_t bits = static_cast<std::uint64_t>(flags);
        return (static_cast<std::uint64_t>(active_mask) & bits) == bits;
    }
};

} // namespace detail

/// @brief Read-only, non-owning base mesh descriptors passed by value to Kokkos kernels.
/// @tparam Space Kokkos memory space of the arrays, for example `Kokkos::HostSpace`.
/// Defaults to `execution::MemorySpace`.
template <class Space = execution::MemorySpace>
using MeshView = detail::MeshArrays<Space, false>;

} // namespace krona::mesh::device
