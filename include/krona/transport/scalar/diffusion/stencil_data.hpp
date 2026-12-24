#pragma once

#include <krona/math/vector3.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace krona::transport::scalar::diffusion {

/// @brief Computes the owner interpolation weight from the two cell centres and the face plane.
/// @tparam Real Floating-point type used for the geometry calculation.
/// @param owner_to_face Vector from the owner cell centroid to the face centroid.
/// @param normal Unit face normal pointing from owner to neighbour.
/// @param height Projected owner-to-neighbour centre separation along `normal`.
/// @return Owner weight `(height - dot(owner_to_face, normal)) / height`.
/// @details The neighbour's projected distance is `height - dot(owner_to_face, normal)`.
template<class Real>
KOKKOS_INLINE_FUNCTION Real geometric_owner_weight(
    math::Vector3<Real> owner_to_face, math::Vector3<Real> normal, Real height) {
    return (height - owner_to_face.dot(normal)) / height;
}

/// @brief Computes the nonorthogonal part of the outward area vector.
/// @tparam Real Floating-point type used for the geometry calculation.
/// @param displacement Vector from the owner centroid to the neighbour centroid.
/// @param normal Unit face normal pointing from owner to neighbour.
/// @param area Face area.
/// @param height Projected owner-to-neighbour centre separation along `normal`.
/// @return Area vector residual `area * (normal - displacement * (|normal|^2 / height))`.
/// @details Keeps `normal.norm2()` in the formula to match the mesh cache's rounding.
template<class Real>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> nonorthogonal_area(
    math::Vector3<Real> displacement, math::Vector3<Real> normal, Real area, Real height) {
    return area * (normal - displacement * (normal.norm2() / height));
}

/// @brief Data passed to coefficient and correction providers for a face between real cells.
/// @tparam Real Arithmetic type used by the diffusion operator.
/// @details The normal and cell ordering follow the mesh owner, including when processing the neighbour row.
template<class Real>
struct InteriorFaceContext {
    LocalIndex face = 0;         ///< Local index of this face.
    LocalIndex owner = 0;        ///< Cell from which the face normal points out.
    LocalIndex neighbour = -1;   ///< Opposite real cell, including an MPI ghost if applicable.
    Real x = 0, y = 0, z = 0;    ///< Face centroid in mesh coordinates.
    Real nx = 0, ny = 0, nz = 0; ///< Unit normal pointing from owner to neighbour.
    Real distance = 0;           ///< Positive centre separation projected onto the normal.
    Real area = 0;               ///< Face area.
    Real time = 0;               ///< Physical evaluation time supplied to the providers.
    Real owner_weight = 0;       ///< Geometric weight used for cell coefficients and gradients.
};

/// @brief Geometry sampled once for an interior or MPI interface face contribution.
/// @tparam Real Arithmetic type used by the diffusion operator.
template<class Real>
struct InteriorMetrics {
    InteriorFaceContext<Real> context;   ///< Owner-oriented data supplied to face providers.
    Real area_over_distance = 0;         ///< Multiplier for the two-point diffusive conductance.
    math::Vector3<Real> nonorthogonal{}; ///< Area vector used to project the correction gradient.
};

/// @brief Borrows row incidence, primary mesh geometry and optional metric arrays.
/// @tparam Space Kokkos memory space of the borrowed views.
template<class Space>
struct StencilData {
    using Index = mesh::device::detail::MeshArray<LocalIndex, Space, false>;    ///< Borrowed local-ID array.
    using Metric = mesh::device::detail::MeshArray<GeometryReal, Space, false>; ///< Borrowed geometric data.
    using Offset = mesh::device::detail::MeshArray<std::size_t, Space, false>;  ///< Borrowed cell-to-face offsets.

    Index face_owner;                             ///< Owner-cell ID for each face.
    Index face_neigh;                             ///< Neighbour-cell ID for each inner face.
    Index faces;                                  ///< Flattened local face IDs incident to each owned cell.
    Offset offsets;                               ///< Start and end positions of each owned cell in `faces`.
    Metric cell_x, cell_y, cell_z;                ///< Cell centroid coordinates, including MPI ghosts.
    Metric face_x, face_y, face_z;                ///< Face centroid coordinates.
    Metric normal_x, normal_y, normal_z;          ///< Owner-oriented unit normals.
    Metric area;                                  ///< Face areas.
    Metric distance;                              ///< Cached projected centre separation.
    Metric area_over_distance;                    ///< Cached two-point geometric conductance factor.
    Metric owner_weight;                          ///< Cached geometric interpolation weight of the owner.
    Metric non_ortho_x, non_ortho_y, non_ortho_z; ///< Cached nonorthogonal area vector components.
    mesh::AuxGeomType cached;                     ///< Mask of available cached geometry arrays.

    /// @brief Captures the arrays needed by interior-face kernels.
    /// @param mesh Primary owner/neighbour and geometry arrays.
    /// @param conn Cell-to-face lists for the same local mesh; callers using only `interior()` may pass `{}`.
    /// @param geometry Optional precomputed diffusion metrics; pass `{}` to compute them on demand.
    StencilData(mesh::device::MeshView<Space> mesh, mesh::device::AuxConnectivityView<Space> conn,
                mesh::device::AuxGeometryView<Space> geometry)
        : face_owner(mesh.connectivity.face_owner),
          face_neigh(mesh.connectivity.face_neigh), faces(conn.cell_faces), offsets(conn.cell_faces_offsets),
          cell_x(mesh.geometry.cell_centroid_x), cell_y(mesh.geometry.cell_centroid_y),
          cell_z(mesh.geometry.cell_centroid_z), face_x(mesh.geometry.face_centroid_x),
          face_y(mesh.geometry.face_centroid_y), face_z(mesh.geometry.face_centroid_z),
          normal_x(mesh.geometry.face_normal_x), normal_y(mesh.geometry.face_normal_y),
          normal_z(mesh.geometry.face_normal_z), area(mesh.geometry.face_area),
          distance(geometry.face_normal_dist), area_over_distance(geometry.face_area_over_normal_dist),
          owner_weight(geometry.face_interp_weight), non_ortho_x(geometry.face_non_ortho_x),
          non_ortho_y(geometry.face_non_ortho_y), non_ortho_z(geometry.face_non_ortho_z),
          cached(geometry.active_mask) {}

    /// @brief Gets the metrics for an interior or MPI interface face, computing missing entries.
    /// @tparam Real Arithmetic type used to return the metrics.
    /// @tparam Corrected True when the caller also projects a face gradient.
    /// @param face Local ID of a face between two real cells.
    /// @param time Evaluation time for custom coefficient and correction providers.
    /// @return Context, two-point `area / distance`, and optional nonorthogonal area vector.
    template<class Real, bool Corrected>
    KOKKOS_INLINE_FUNCTION InteriorMetrics<Real> interior(LocalIndex face, Real time) const {
        using MetricReal = std::common_type_t<Real, GeometryReal>;
        using Vector = math::Vector3<MetricReal>;
        using mesh::AuxGeomType;
        const std::size_t f = static_cast<std::size_t>(face);
        const auto owner = face_owner(f), neighbour = face_neigh(f);
        const std::size_t i = static_cast<std::size_t>(owner);
        const Vector n{normal_x(f), normal_y(f), normal_z(f)};
        const Vector centre{face_x(f), face_y(f), face_z(f)};
        const MetricReal face_area = area(f);
        const bool cached_height = has(AuxGeomType::FaceNormalDistance);
        const bool cached_correction = has(AuxGeomType::FaceNonOrthogonalityVector);
        const bool cached_weight = has(AuxGeomType::FaceInterpolationWeights);
        const bool needs_connection = !cached_height || (Corrected && !cached_correction);
        Vector origin{};
        if (needs_connection || !cached_weight) origin = cell_centre<MetricReal>(i);
        Vector d{};
        if (needs_connection)
            d = cell_centre<MetricReal>(static_cast<std::size_t>(neighbour)) - origin;
        const MetricReal h = cached_height ? MetricReal{distance(f)} : d.dot(n);
        const auto ratio = has(AuxGeomType::FaceAreaOverNormalDistance)
            ? MetricReal{area_over_distance(f)} : face_area / h;
        const auto weight = cached_weight
            ? MetricReal{owner_weight(f)} : geometric_owner_weight(centre - origin, n, h);

        InteriorMetrics<Real> result{{face, owner, neighbour, static_cast<Real>(centre.x),
            static_cast<Real>(centre.y), static_cast<Real>(centre.z), static_cast<Real>(n.x),
            static_cast<Real>(n.y), static_cast<Real>(n.z), static_cast<Real>(h),
            static_cast<Real>(face_area), time, static_cast<Real>(weight)}, static_cast<Real>(ratio)};
        if constexpr (Corrected) {
            const auto vector = cached_correction
                ? Vector{non_ortho_x(f), non_ortho_y(f), non_ortho_z(f)}
                : nonorthogonal_area(d, n, face_area, h);
            result.nonorthogonal = math::cast<Real>(vector);
        }
        return result;
    }

private:
    /// @brief Reports whether the requested metric is cached.
    /// @param metric Bit identifying an auxiliary geometry array.
    /// @return True when the bit is set in `cached`.
    KOKKOS_INLINE_FUNCTION bool has(mesh::AuxGeomType metric) const {
        return (static_cast<std::uint64_t>(cached) & static_cast<std::uint64_t>(metric)) != 0;
    }

    /// @brief Reads one cell centroid in the requested arithmetic type.
    /// @tparam Real Floating-point type for the returned coordinates.
    /// @param i Local cell index.
    /// @return Cell centroid vector in `Real`.
    template<class Real>
    KOKKOS_INLINE_FUNCTION math::Vector3<Real> cell_centre(std::size_t i) const {
        return {cell_x(i), cell_y(i), cell_z(i)};
    }
};

} // namespace krona::transport::scalar::diffusion
