#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

namespace krona::mesh::generation::hex {

/// @brief Local HEXA_8 corner coordinates in `(xi, eta, zeta)` order.
inline constexpr std::array<std::array<std::size_t, 3>, 8> corners = {
    {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};

/// @brief Local block edges directed along increasing `xi`, `eta`, and `zeta` (four per axis).
inline constexpr std::array<std::pair<std::size_t, std::size_t>, 12> edges = {
    {{0, 1}, {3, 2}, {4, 5}, {7, 6}, {0, 3}, {1, 2}, {4, 7}, {5, 6}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}};

/// @brief Face corners in local parametric `(u, v)` order: `(0,0)`, `(1,0)`, `(1,1)`, `(0,1)`.
inline constexpr std::array<std::array<std::size_t, 4>, 6> faces = {
    {{0, 1, 2, 3}, {0, 1, 5, 4}, {1, 2, 6, 5}, {3, 2, 6, 7}, {0, 3, 7, 4}, {4, 5, 6, 7}}};

/// @brief Outward-wound corner order for bottom, front, right, back, left, and top faces.
inline constexpr std::array<std::array<std::size_t, 4>, 6> outward_faces = {
    {{0, 3, 2, 1}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}, {4, 5, 6, 7}}};

/// @brief Local edge indices bounding each face in `{v=0, v=1, u=0, u=1}` order.
/// @details Every referenced edge already runs in increasing local `u` or `v` direction.
inline constexpr std::array<std::array<std::size_t, 4>, 6> face_edges = {
    {{0, 1, 4, 5}, {0, 2, 8, 9}, {5, 7, 9, 10}, {1, 3, 11, 10}, {4, 6, 8, 11}, {2, 3, 6, 7}}};

/// @brief Maps a face's tangential `(u, v)` axes and fixed normal side to block axes.
struct FaceLayout {
    std::size_t u;      ///< Block axis index (`0`, `1`, or `2`) for face parameter `u`.
    std::size_t v;      ///< Block axis index (`0`, `1`, or `2`) for face parameter `v`.
    std::size_t normal; ///< Fixed block axis index perpendicular to the face.
    bool upper;         ///< True on the `axis = 1` face; false on the `axis = 0` face.
};

/// @brief Axis layouts ordered consistently with `faces`, `outward_faces`, and `face_edges`.
inline constexpr std::array<FaceLayout, 6> layouts = {{{0, 1, 2, false},
                                                       {0, 2, 1, false},
                                                       {1, 2, 0, true},
                                                       {0, 2, 1, true},
                                                       {1, 2, 0, false},
                                                       {0, 1, 2, true}}};

/// @brief Canonical unordered edge identifier (`first <= second`).
using EdgeKey = std::pair<std::size_t, std::size_t>;

/// @brief Canonical sorted face vertex key for lookup; perimeter order is checked separately.
using FaceKey = std::array<std::size_t, 4>;

/// @brief Orientation transform mapping a query face's `(u, v)` axes onto a canonical face.
struct FaceOrientation {
    bool swap_uv{false};   ///< Swap `(u, v)` before applying reversals.
    bool reverse_u{false}; ///< Reverse the canonical `u` coordinate (`1 - u` or `N_u - i`).
    bool reverse_v{false}; ///< Reverse the canonical `v` coordinate (`1 - v` or `N_v - j`).

    /// @brief Applies the transform to normalized coordinates `(u, v)` in `[0, 1]^2`.
    /// @param u Query face first coordinate.
    /// @param v Query face second coordinate.
    /// @return Corresponding canonical face coordinates `{s, t}`.
    [[nodiscard]] constexpr std::pair<double, double> map_uv(double u, double v) const noexcept {
        double s = u;
        double t = v;
        if (swap_uv)
            std::swap(s, t);
        if (reverse_u)
            s = 1.0 - s;
        if (reverse_v)
            t = 1.0 - t;
        return {s, t};
    }
};

/// @brief Returns the canonical unordered key for an edge connecting `u` and `v`.
/// @param u First vertex index.
/// @param v Second vertex index.
/// @return Pair `{min(u, v), max(u, v)}`.
[[nodiscard]] constexpr EdgeKey edge_key(std::size_t u, std::size_t v) noexcept {
    return (u <= v) ? EdgeKey{u, v} : EdgeKey{v, u};
}

/// @brief Sorts four face vertex IDs for orientation-independent lookup.
/// @param vertices Four vertex indices forming a quad face.
/// @return Sorted array of the four indices.
[[nodiscard]] inline FaceKey face_key(FaceKey vertices) noexcept {
    std::sort(vertices.begin(), vertices.end());
    return vertices;
}

/// @brief Checks whether two quad vertex lists follow the same perimeter in either direction.
/// @param a First quad vertex list.
/// @param b Second quad vertex list.
/// @return True when `a` is a cyclic shift or reversal of `b`.
[[nodiscard]] inline bool same_perimeter(const FaceKey &a, const FaceKey &b) noexcept {
    for (std::size_t shift = 0; shift < 4; ++shift) {
        bool forward = true;
        bool backward = true;
        for (std::size_t i = 0; i < 4; ++i) {
            forward = forward && a[i] == b[(shift + i) % 4];
            backward = backward && a[i] == b[(shift + 4 - i) % 4];
        }
        if (forward || backward)
            return true;
    }
    return false;
}

/// @brief Computes the axis mapping from `query` face `(u, v)` to `canonical` face `(u, v)`.
/// @param canonical Canonical face corners in `(0,0), (1,0), (1,1), (0,1)` order.
/// @param query Query face corners sharing the same perimeter as `canonical`.
/// @return Orientation transform mapping `query` coordinates into `canonical` coordinates.
[[nodiscard]] inline FaceOrientation map_face_orientation(const FaceKey &canonical,
                                                          const FaceKey &query) noexcept {
    const auto a = static_cast<std::size_t>(
        std::find(canonical.begin(), canonical.end(), query[0]) - canonical.begin());
    const auto b = static_cast<std::size_t>(
        std::find(canonical.begin(), canonical.end(), query[1]) - canonical.begin());

    // Canonical u runs 0 -> 1 and 3 -> 2; corners 1 and 2 sit on canonical u = 1.
    const bool a_u = (a == 1 || a == 2);
    const bool b_u = (b == 1 || b == 2);
    FaceOrientation orient;
    orient.swap_uv = (a_u == b_u);
    orient.reverse_u = a_u;
    orient.reverse_v = (a >= 2);
    return orient;
}

/// @brief Returns the four vertex indices of one local block face in parametric order.
/// @param vertices Eight macro vertex indices in HEXA_8 order.
/// @param face Local face index in `[0, 6)`.
/// @return Global vertex indices in `(0,0), (1,0), (1,1), (0,1)` order.
[[nodiscard]] inline FaceKey face_vertices(const std::array<std::size_t, 8> &vertices,
                                           std::size_t face) noexcept {
    const auto &local = faces[face];
    return {vertices[local[0]], vertices[local[1]], vertices[local[2]], vertices[local[3]]};
}

/// @brief Returns the block-local `(i, j, k)` indices of a boundary cell on `face`.
/// @param cells Cell counts `{N_xi, N_eta, N_zeta}` of the block.
/// @param face Local face index in `[0, 6)`.
/// @param u Valid tangential cell index along the face's local `u` axis.
/// @param v Valid tangential cell index along the face's local `v` axis.
/// @return Cell lattice indices `{i, j, k}`.
[[nodiscard]] inline std::array<std::size_t, 3> boundary_cell(const std::array<std::size_t, 3> &cells,
                                                              std::size_t face, std::size_t u,
                                                              std::size_t v) noexcept {
    const auto &layout = layouts[face];
    std::array<std::size_t, 3> index{};
    index[layout.u] = u;
    index[layout.v] = v;
    index[layout.normal] = layout.upper ? cells[layout.normal] - 1 : 0;
    return index;
}

} // namespace krona::mesh::generation::hex
