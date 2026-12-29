#include "detail/wall_tree.hpp"
#include "detail/wall_triangle.hpp"

#include <numeric>

namespace krona::mesh::host::wall_detail {
namespace {

/// @brief Measures distance to the same vertex-mean fan used by host face geometry.
/// @param mesh Mesh containing the face loop.
/// @param face Local face index.
/// @param query Cell centroid.
/// @return Minimum squared distance over the face triangles.
[[nodiscard]] Real face_squared(const MeshPart& mesh, std::size_t face, const Vector& query) noexcept {
    const auto first = mesh.face_nodes_offsets[face];
    const auto count = mesh.face_nodes_offsets[face + 1] - first;
    std::array<Vec3, 4> v;
    for (std::size_t i = 0; i < count; ++i)
        v[i] = geometry_detail::point(mesh, mesh.face_nodes[first + i]);
    const Vec3 p{query[0], query[1], query[2]};
    if (count == 3) return triangle_squared(p, v[0], v[1], v[2]);

    // Form the fan around a local origin to preserve small offsets on translated meshes.
    const auto origin = v[0];
    for (auto& vertex : v) vertex = vertex - origin;
    const auto centre = (v[1] + v[2] + v[3]) * Real{0.25};
    Real best = infinity;
    for (std::size_t i = 0; i < 4; ++i)
        best = std::min(best, triangle_squared(p - origin, centre, v[i], v[(i + 1) % 4]));
    return best;
}

} // namespace

void Box::include(const Vector& p, Real radius) noexcept {
    for (std::size_t i = 0; i < 3; ++i) {
        low[i] = std::min(low[i], p[i] - radius);
        high[i] = std::max(high[i], p[i] + radius);
    }
}

Real Box::distance_squared(const Vector& p) const noexcept {
    Real sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto d = std::max({low[i] - p[i], p[i] - high[i], Real{0}});
        sum += d * d;
    }
    return sum;
}

WallTree::WallTree(const MeshPart& mesh, std::span<const std::uint8_t> mask) : mesh_(mesh) {
    const auto faces = static_cast<std::size_t>(mesh.n_faces);
    const auto nodes = static_cast<std::size_t>(mesh.n_nodes);
    if (mesh.face_nodes_offsets.size() != faces + 1 || mesh.face_nodes_offsets.back() != mesh.face_nodes.size() ||
        mesh.face_patch.size() != faces || mesh.node_x.size() != nodes ||
        mesh.node_y.size() != nodes || mesh.node_z.size() != nodes || !mesh.faces_grouped)
        mpi::fatal("Geometric wall distance requires face loops and node coordinates and grouped faces");

    for (auto f = static_cast<std::size_t>(mesh.n_inner_faces); f < faces; ++f) {
        const auto patch = mesh.face_patch[f];
        if (patch < 0) continue;
        const auto id = static_cast<std::size_t>(patch);
        if (id >= mask.size()) mpi::fatal("Invalid wall patch index");
        if (!mask[id]) continue;
        const auto first = mesh.face_nodes_offsets[f], end = mesh.face_nodes_offsets[f + 1];
        if (end > mesh.face_nodes.size() || first > end || (end - first != 3 && end - first != 4))
            mpi::fatal("Geometric wall distance requires triangular or quadrilateral faces");
        for (auto j = first; j < end; ++j)
            if (mesh.face_nodes[j] < 0 || mesh.face_nodes[j] >= mesh.n_nodes)
                mpi::fatal("Invalid wall face node index");
        faces_.push_back(f);
    }
    if (!faces_.empty()) build(0, faces_.size());
}

void WallTree::build(std::size_t begin, std::size_t end) {
    constexpr std::size_t leaf_size = 4;
    const auto index = nodes_.size();
    Box box;
    for (auto i = begin; i < end; ++i) {
        const auto f = faces_[i];
        for (auto j = mesh_.face_nodes_offsets[f]; j < mesh_.face_nodes_offsets[f + 1]; ++j) {
            const auto v = geometry_detail::point(mesh_, mesh_.face_nodes[j]);
            box.include({v.x, v.y, v.z});
        }
    }
    nodes_.push_back({box, begin, end});
    if (end - begin <= leaf_size) return;

    const auto extent = aux_detail::subtract(box.high, box.low);
    const auto axis = static_cast<std::size_t>(std::max_element(extent.begin(), extent.end()) - extent.begin());
    const auto middle = std::midpoint(begin, end);
    auto range = std::span{faces_}.subspan(begin, end - begin);
    std::nth_element(range.begin(), range.begin() + static_cast<std::ptrdiff_t>(middle - begin), range.end(),
        [&](std::size_t a, std::size_t b) {
            return aux_detail::face_center(mesh_, a)[axis] < aux_detail::face_center(mesh_, b)[axis];
        });
    build(begin, middle);
    nodes_[index].right = nodes_.size();
    build(middle, end);
}

Real WallTree::search(std::size_t index, const Vector& p, Real best) const noexcept {
    const auto& node = nodes_[index];
    if (node.right == 0) {
        for (auto i = node.begin; i < node.end; ++i)
            best = std::min(best, face_squared(mesh_, faces_[i], p));
        return best;
    }
    auto near = index + 1, far = node.right;
    auto lower = nodes_[near].box.distance_squared(p);
    auto upper = nodes_[far].box.distance_squared(p);
    if (upper < lower) {
        std::swap(near, far);
        std::swap(lower, upper);
    }
    if (lower < best) best = search(near, p, best);
    if (upper < best) best = search(far, p, best);
    return best;
}

Real WallTree::nearest(const Vector& p) const noexcept {
    return nodes_.empty() ? infinity : std::sqrt(search(0, p, infinity));
}

} // namespace krona::mesh::host::wall_detail
