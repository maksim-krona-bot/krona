#pragma once

#include <krona/mpi/error.hpp>
#include <krona/mesh/device/mesh_view.hpp>

#include <string_view>

namespace krona::transport::detail {

/// @brief Checks the numbering and geometry arrays borrowed by a boundary manager.
/// @tparam Mesh Device mesh with face geometry and optional cell geometry.
/// @tparam Boundary Manager or projection exposing geometry_view().
/// @param m Mesh used by the operator.
/// @param boundary Source of the boundary geometry.
/// @param message Operator-specific diagnostic on mismatch.
template<class Mesh, class Boundary>
void validate_boundary_mesh(const Mesh& m, const Boundary& boundary, std::string_view message) {
    const auto b = boundary.geometry_view();
    const auto& g = m.geometry;
    mpi::require(b.n_cells == m.sizes.n_cells && b.n_inner_faces == m.sizes.n_inner_faces &&
        b.face_owner.data() == m.connectivity.face_owner.data() &&
        b.face_x.data() == g.face_centroid_x.data() && b.face_y.data() == g.face_centroid_y.data() &&
        b.face_z.data() == g.face_centroid_z.data() &&
        b.normal_x.data() == g.face_normal_x.data() && b.normal_y.data() == g.face_normal_y.data() &&
        b.normal_z.data() == g.face_normal_z.data() && b.face_area.data() == g.face_area.data(),
        message);
    if (m.has(mesh::device::MeshData::CellGeometry))
        mpi::require(b.cell_x.data() == g.cell_centroid_x.data() && b.cell_y.data() == g.cell_centroid_y.data() &&
                     b.cell_z.data() == g.cell_centroid_z.data(), message);
}

/// @brief Requires a boundary manager to borrow the same geometry and patch ranges as the operator.
/// @tparam Plan Transport operator plan exposing mesh_view() and catalog().
/// @tparam Boundary Boundary manager exposing geometry_view() and for_each_patch().
/// @param plan Plan defining the compute mesh and authoritative patch ranges.
/// @param boundary Boundary manager checked against plan.
template<class Plan, class Boundary>
void validate_face_boundary(const Plan& plan, const Boundary& boundary) {
    validate_boundary_mesh(plan.mesh_view(), boundary, "Transport: boundary manager must use the same compute mesh");
    const auto& catalog = plan.catalog();
    const auto patches = catalog.patches();
    boundary.for_each_patch([&](auto range, const auto&) {
        const auto id = range.patch_id;
        mpi::require(id == -1 || (id >= 0 && static_cast<std::size_t>(id) < patches.size()),
                     "Transport: unknown boundary patch");
        const auto expected = id == -1 ? catalog.unlabelled() : patches[static_cast<std::size_t>(id)].range;
        mpi::require(expected.begin == range.begin && expected.end == range.end,
                     "Transport: boundary catalog differs from plan");
    });
}

} // namespace krona::transport::detail
