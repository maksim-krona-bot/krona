#pragma once

#include "aux_detail.hpp"

#include <krona/mpi/communicator.hpp>

#include <limits>
#include <span>

namespace krona::mesh::host::wall_detail {

using aux_detail::Vector;
using Real = Vector::value_type;
inline constexpr Real infinity = std::numeric_limits<Real>::infinity();

/// @brief Selects the same faces for the graph and geometric distance methods.
struct WallSelection {
    std::span<const std::uint8_t> patches; ///< One flag for each labelled patch.
    bool unlabelled;                       ///< Common condition for all remaining boundary faces.

    /// @brief Checks a boundary face against the replicated wall flags.
    /// @param patch Face label or invalid_patch_id.
    /// @return Whether the face contributes to wall distance.
    bool operator()(PatchId patch) const {
        if (patch == invalid_patch_id) return unlabelled;
        const auto id = static_cast<std::size_t>(patch);
        if (id >= patches.size()) mpi::fatal("Invalid wall patch index");
        return patches[id] != 0;
    }
};

/// @brief Bounds a set of wall faces or cell search regions. An inverted box is empty.
struct Box {
    Vector low{infinity, infinity, infinity};     ///< Coordinate minima.
    Vector high{-infinity, -infinity, -infinity}; ///< Coordinate maxima.

    /// @brief Includes a point or an axis-aligned cube around it.
    /// @param p Cube centre.
    /// @param radius Half width along each coordinate axis.
    void include(const Vector& p, Real radius = 0) noexcept;

    /// @brief Checks whether the box contains any points.
    /// @return True for an inverted interval.
    [[nodiscard]] bool empty() const noexcept { return low[0] > high[0]; }

    /// @brief Computes a lower bound on the squared distance to any enclosed face.
    /// @param p Query point.
    /// @return Squared Euclidean distance to the box.
    [[nodiscard]] Real distance_squared(const Vector& p) const noexcept;
};

/// @brief Local median-split hierarchy over wall faces. The mesh owns all vertex coordinates.
class WallTree {
public:
    /// @brief Indexes the selected local boundary faces.
    /// @param mesh Grouped mesh that outlives the tree.
    /// @param mask Patch selection in mesh order.
    WallTree(const MeshPart& mesh, WallSelection mask);

    /// @brief Returns the root bounds for distributed pruning.
    /// @return Empty box if this rank has no selected faces.
    [[nodiscard]] Box bounds() const noexcept { return nodes_.empty() ? Box{} : nodes_.front().box; }

    /// @brief Queries the local wall surface.
    /// @param p Cell centroid in physical coordinates.
    /// @return Minimum distance or infinity when the surface is empty.
    [[nodiscard]] Real nearest(const Vector& p) const noexcept;

private:
    /// @brief Covers a contiguous face range. The left child immediately follows its parent.
    struct Node {
        Box box;               ///< Bounds of all vertices in the subtree.
        std::size_t begin = 0; ///< First face in the range.
        std::size_t end = 0;   ///< One past the last face.
        std::size_t right = 0; ///< Right child index, zero for a leaf.
    };

    const MeshPart& mesh_;           ///< Borrowed mesh geometry and face loops.
    std::vector<std::size_t> faces_; ///< Permutation of selected face indices.
    std::vector<Node> nodes_;        ///< Tree in depth-first order.

    /// @brief Appends the subtree for a nonempty half-open range.
    /// @param begin First face in the permutation.
    /// @param end Exclusive upper bound.
    void build(std::size_t begin, std::size_t end);

    /// @brief Visits the nearer child first and prunes boxes outside the current bound.
    /// @param index Node to visit.
    /// @param p Query point.
    /// @param best Current squared distance bound.
    /// @return Updated squared distance bound.
    [[nodiscard]] Real search(std::size_t index, const Vector& p, Real best) const noexcept;
};

/// @brief Queries local and remote walls without gathering surface meshes.
/// @param mesh Local mesh with current centroids and face nodes.
/// @param comm Private communicator for point queries.
/// @param mask Replicated wall selection.
/// @param distance Output array initialized to infinity. Only owned entries are written.
void geometric_distance(const MeshPart& mesh, mpi::CommView comm, WallSelection mask,
                        std::span<GeometryReal> distance);

} // namespace krona::mesh::host::wall_detail
