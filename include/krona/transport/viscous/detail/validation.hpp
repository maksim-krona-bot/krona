#pragma once

#include <krona/execution/types.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/face_range.hpp>
#include <cmath>
#include <type_traits>

namespace krona::transport::viscous::detail {

/// @brief Checks BSR block width (5x5), memory accessibility, and entry-map extents.
/// @tparam Exec Kokkos execution space that will write the matrix blocks.
/// @tparam Blocks Writable rank-3 block view.
/// @tparam Entries Face/row-to-entry index map.
/// @tparam Sizes Local mesh sizes struct.
/// @param blocks Matrix block storage to check.
/// @param entries Index map matching the local mesh.
/// @param sizes Local mesh counts (`n_own`, `n_inner_faces`, `n_internal_faces`).
template<class Exec, class Blocks, class Entries, class Sizes>
void validate_target(const Blocks& blocks, const Entries& entries, const Sizes& sizes) {
    using Value = typename Blocks::value_type;
    static_assert(Blocks::rank == 3 && std::is_floating_point_v<Value> && !std::is_const_v<Value>);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename Blocks::memory_space>::accessible &&
                  Kokkos::SpaceAccessibility<Exec, typename Entries::memory_space>::accessible);
    mpi::require(blocks.extent(1) == 5 && blocks.extent(2) == 5 &&
                 entries.diagonal.extent(0) == static_cast<std::size_t>(sizes.n_own) &&
                 entries.owner_entries.extent(0) == static_cast<std::size_t>(sizes.n_inner_faces) &&
                 entries.neighbour_entries.extent(0) == static_cast<std::size_t>(sizes.n_internal_faces),
                 "Viscous: Jacobian target does not match the mesh");
}

/// @brief Resolves and checks a half-open inner-face range (`end == -1` selects through `count`).
/// @param faces Requested inner-face interval.
/// @param count Number of local inner faces (`n_inner_faces`).
/// @return Validated half-open face interval.
inline FaceRange inner_range(FaceRange faces, LocalIndex count) {
    if (faces.end == -1) faces.end = count;
    mpi::require(faces.begin >= 0 && faces.end >= faces.begin && faces.end <= count,
                 "Viscous: invalid inner face range");
    return faces;
}

/// @brief Checks boundary model traits, execution instance agreement, finite `time`, and shared mesh geometry.
/// @tparam Plan Operator plan type borrowed by the viscous operator.
/// @tparam Boundary Physical boundary manager type.
/// @tparam R Scalar type of the evaluation time.
/// @param plan Viscous/Euler operator plan serving as reference.
/// @param boundary Finalized boundary manager to check.
/// @param time Evaluation time for boundary profiles.
template<class Plan, class Boundary, class R>
void validate_boundary(const Plan& plan, const Boundary& boundary, R time) {
    static_assert(Boundary::model_type::compressible && Boundary::model_type::thermal);
    mpi::require(boundary.execution_space() == plan.execution_space_instance(),
                 "Viscous: boundary execution instance differs from the operator");
    mpi::require(std::isfinite(time), "Viscous: time must be finite");
    transport::detail::validate_face_boundary(plan, boundary);
}

} // namespace krona::transport::viscous::detail
