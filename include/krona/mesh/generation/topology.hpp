#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/curve.hpp>
#include <krona/mesh/generation/hex.hpp>
#include <krona/mesh/generation/surface.hpp>
#include <krona/mesh/generation/tfi.hpp>
#include <krona/mpi/communicator.hpp>

namespace krona::mesh::generation {

/// @brief Describes one unique macro edge in increasing vertex ID order.
struct MacroEdge {
    std::size_t v0{0};              ///< Smaller global macro vertex ID.
    std::size_t v1{0};              ///< Larger global macro vertex ID.
    std::size_t num_cells{0};       ///< Number of subdivisions along the edge.
    std::uint64_t global_start_id{0}; ///< First one-based ID for interior edge nodes (0 if `num_cells == 1`).
};

/// @brief Describes one unique macro face in the first incident block's parametric orientation.
struct MacroFaceDesc {
    std::array<std::size_t, 4> vertices{}; ///< Vertex IDs in `(0,0), (1,0), (1,1), (0,1)` order.
    std::size_t incident_blocks{1};        ///< Number of blocks sharing this face (1 = exterior, 2 = internal).
    std::size_t cells_u{0};                ///< Cell count along the canonical `u` axis.
    std::size_t cells_v{0};                ///< Cell count along the canonical `v` axis.
    std::uint64_t global_start_id{0};      ///< First one-based ID for interior face nodes.
};

/// @brief Holds shared macro-entity numbering, compiled curved geometry, and streaming coordinate queries.
/// @details Memory scales strictly with the number of macro entities (vertices, edges, faces, blocks),
/// not with the total generated node or cell count. Coordinates are evaluated on demand using
/// straight trilinear interpolation or 3D Gordon-Hall TFI with analytic/revolved face surfaces.
class MacroTopology {
public:
    /// @brief Validates `config`, resolves shared entities, compiles curves/surfaces, and builds patches.
    /// @param config Physical generator configuration (must remain unchanged for later coordinate queries).
    /// @param comm Live MPI communicator used solely to select rank 0 for automatic-patch warnings.
    /// @details Local operation (no MPI collectives). Calling `build()` again replaces previous state cleanly.
    void build(const GeneratorConfig &config, mpi::CommView comm) noexcept;

    /// @brief Returns the unique one-based global node ID for a block lattice position.
    /// @param block_idx Zero-based macro block index.
    /// @param i Lattice index in `[0, N_xi]`.
    /// @param j Lattice index in `[0, N_eta]`.
    /// @param k Lattice index in `[0, N_zeta]`.
    /// @return Unique one-based global node ID.
    [[nodiscard]] std::uint64_t get_node_id(std::size_t block_idx, std::size_t i, std::size_t j,
                                            std::size_t k) const noexcept;

    /// @brief Evaluates the physical coordinate of one global node ID.
    /// @param global_node_id One-based global node ID in `[1, total_nodes()]`.
    /// @param config Unchanged configuration passed to `build()`.
    /// @return Physical 3D node coordinate.
    [[nodiscard]] Vec3 evaluate_node_coord(std::uint64_t global_node_id,
                                           const GeneratorConfig &config) const noexcept;

    /// @brief Evaluates a contiguous interval of global node IDs into caller-provided arrays.
    /// @param first_node_id First one-based node ID in the interval.
    /// @param count Number of consecutive nodes to evaluate (`0` accepts null pointers).
    /// @param config Unchanged configuration passed to `build()`.
    /// @param x Output buffer holding at least `count` x coordinates.
    /// @param y Output buffer holding at least `count` y coordinates.
    /// @param z Output buffer holding at least `count` z coordinates.
    void evaluate_node_coords(std::uint64_t first_node_id, std::size_t count, const GeneratorConfig &config,
                              double *x, double *y, double *z) const noexcept;

    /// @brief Returns a zero-based global cell's eight one-based `HEXA_8` node IDs.
    /// @param global_cell_id Zero-based global cell index in `[0, total_cells())`.
    /// @return Eight global node IDs in CGNS `HEXA_8` corner order.
    [[nodiscard]] std::array<std::uint64_t, 8> get_cell_nodes(std::uint64_t global_cell_id) const noexcept;

    /// @brief Returns one block cell's eight one-based `HEXA_8` node IDs.
    /// @param block_idx Zero-based macro block index.
    /// @param i Cell index in `[0, N_xi)`.
    /// @param j Cell index in `[0, N_eta)`.
    /// @param k Cell index in `[0, N_zeta)`.
    /// @return Eight global node IDs in CGNS `HEXA_8` corner order.
    [[nodiscard]] std::array<std::uint64_t, 8>
    get_block_cell_nodes(std::size_t block_idx, std::size_t i, std::size_t j, std::size_t k) const noexcept;

    /// @brief Decodes a zero-based global cell ID into its owning block and local cell indices.
    /// @param global_cell_id Zero-based global cell index in `[0, total_cells())`.
    /// @param block_idx Receives the owning macro block index.
    /// @param i Receives the cell index along `xi`.
    /// @param j Receives the cell index along `eta`.
    /// @param k Receives the cell index along `zeta`.
    void get_cell_block_and_ijk(std::uint64_t global_cell_id, std::size_t &block_idx, std::size_t &i,
                                std::size_t &j, std::size_t &k) const noexcept;

    /// @brief Borrows validated explicit patches followed by any automatic catch-all patch.
    /// @return Const reference to the ordered boundary patch list.
    [[nodiscard]] const std::vector<BoundaryPatch> &boundary_patches() const noexcept {
        return boundary_patches_;
    }

    /// @brief Resolves a macro face key to its owning block index and local face index.
    /// @param key Sorted vertex key from `hex::face_key()`.
    /// @param block_idx Receives the canonical owner block index.
    /// @param local_face_idx Receives the local face index in `[0, 6)`.
    /// @return True if the face belongs to a block in this topology.
    [[nodiscard]] bool find_face_owner(const hex::FaceKey &key, std::size_t &block_idx,
                                       std::size_t &local_face_idx) const noexcept;

    /// @brief Returns the total number of unique generated nodes.
    /// @return Global node count.
    [[nodiscard]] std::uint64_t total_nodes() const noexcept { return total_nodes_; }

    /// @brief Returns the total number of generated `HEXA_8` volume cells.
    /// @return Global cell count.
    [[nodiscard]] std::uint64_t total_cells() const noexcept { return total_cells_; }

private:
    /// @brief Resets storage, resolves shared macro edges/faces, and builds grading distributions.
    void build_blocks(const GeneratorConfig &config);

    /// @brief Compiles canonical edge curves and face surfaces and binds per-block geometry views.
    void build_geometry(const GeneratorConfig &config);

    /// @brief Assigns deterministic contiguous one-based node IDs across all four topological strata.
    void assign_node_ids(std::size_t num_macro_vertices);

    /// @brief Builds compact coordinate descriptors and checks shared edge grading consistency.
    void build_node_sources(const GeneratorConfig &config);

    /// @brief Validates explicit patches and collects unassigned exterior macro faces.
    void build_boundary_patches(const GeneratorConfig &config, mpi::CommView comm);

    std::uint64_t total_nodes_{0}; ///< Total unique generated nodes across all blocks.
    std::uint64_t total_cells_{0}; ///< Total generated volume cells across all blocks.

    std::vector<MacroEdge> edges_;                     ///< Unique macro edges indexed by `edge_lookup_`.
    std::vector<MacroFaceDesc> faces_;                 ///< Unique macro faces indexed by `face_lookup_`.
    std::map<hex::EdgeKey, std::size_t> edge_lookup_;  ///< Ordered lookup from canonical edge key to index.
    std::map<hex::FaceKey, std::size_t> face_lookup_;  ///< Ordered lookup from sorted face key to index.
    std::vector<CompiledCurve> edge_curves_;           ///< One compiled curve per entry in `edges_`.
    std::vector<bool> edge_curve_reversed_;            ///< True if `edge_curves_[i]` runs opposite `v0 -> v1`.
    std::vector<CompiledSurface> face_surfaces_;       ///< One compiled surface per entry in `faces_`.
    std::vector<hex::FaceKey> face_surface_verts_;     ///< Canonical perimeter of `face_surfaces_[i]`.
    std::vector<BoundaryPatch> boundary_patches_;      ///< Validated explicit patches plus optional automatic patch.

    /// @brief Per-block shared-entity references, grading arrays, and compiled geometry metadata.
    struct BlockTopo {
        std::array<std::size_t, 8> vertices{};                 ///< Global macro vertex IDs.
        std::array<std::pair<std::size_t, bool>, 12> edges{};  ///< `{edge_idx, reversed}` per local edge.
        /// @brief Links a local block face to its canonical `MacroFaceDesc`.
        struct FaceRef {
            std::size_t index{0};           ///< Index into `faces_`.
            hex::FaceOrientation orient{};  ///< Transform from block face `(u, v)` to canonical `(u, v)`.
        };
        std::array<FaceRef, 6> faces{};                        ///< Canonical face bindings.
        std::array<hex::FaceOrientation, 6> surface_orient{};  ///< Block face `(u, v)` to `face_surfaces_` `(s, t)`.
        std::array<std::size_t, 6> meridian_edge{};            ///< Local edge index for `REVOLVED` faces.
        std::array<bool, 6> meridian_reversed{};               ///< True if meridian curve runs opposite canonical `s`.
        bool is_trilinear{true};                               ///< True when all edges are lines and faces are Coons.
        std::uint64_t vol_start_id{0};                         ///< First one-based ID for interior volume nodes.
        std::size_t vol_count{0};                              ///< Count of interior volume nodes.
        std::vector<double> dist_x;                            ///< Normalized node coordinates along `xi`.
        std::vector<double> dist_y;                            ///< Normalized node coordinates along `eta`.
        std::vector<double> dist_z;                            ///< Normalized node coordinates along `zeta`.
    };
    std::vector<BlockTopo> blocks_;         ///< Per-block topology and compiled metadata.
    std::vector<std::uint64_t> cell_offsets_; ///< Prefix sums of block cell counts (`size = n_blocks + 1`).

    /// @brief Compact descriptor mapping a contiguous global node-ID interval to a block lattice box.
    struct NodeRange {
        std::uint64_t first{0};               ///< First one-based global node ID in this range.
        std::uint64_t count{0};               ///< Number of consecutive node IDs.
        std::size_t block_idx{0};             ///< Canonical owner block index.
        std::array<std::size_t, 3> origin{};  ///< Starting `(i, j, k)` lattice coordinate.
        std::array<std::size_t, 3> shape{1, 1, 1}; ///< Box extents along `(i, j, k)`.
        bool reversed{false};                 ///< True when canonical edge ordering runs backward along `axis`.
        std::size_t axis{0};                  ///< Active axis for edge ranges.
    };
    std::size_t num_macro_vertices_{0};              ///< Count of stratum-0 macro vertices (`[1, N_v]`).
    std::vector<NodeRange> node_ranges_;             ///< Sorted non-overlapping descriptors for strata 1..3.
    std::vector<std::pair<std::size_t, std::size_t>> face_owners_; ///< `{block_idx, local_face_idx}` per unique face.

    /// @brief Assembles a borrowed `BlockGeometry` view for evaluating block `b`.
    /// @param block_idx Valid macro block index.
    /// @param config Unchanged configuration providing corner coordinates.
    /// @return Borrowed geometry descriptor valid while `this` and `config` live.
    [[nodiscard]] BlockGeometry make_block_geometry(std::size_t block_idx,
                                                    const GeneratorConfig &config) const noexcept;

    /// @brief Locates the compact descriptor containing a valid non-vertex node ID.
    [[nodiscard]] const NodeRange &find_node_range(std::uint64_t id) const noexcept;

    /// @brief Inserts or reuses a macro edge and checks matching cell counts (`O(log E)`).
    std::size_t find_or_add_edge(std::size_t u, std::size_t v, std::size_t cells);

    /// @brief Inserts or reuses a macro face and checks perimeter and incidence (`O(log F)`).
    std::size_t find_or_add_face(const hex::FaceKey &quad_v, std::size_t cu, std::size_t cv);
};

} // namespace krona::mesh::generation
