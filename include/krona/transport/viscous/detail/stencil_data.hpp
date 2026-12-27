#pragma once

#include <krona/mesh/device/aux_view.hpp>
#include <krona/transport/compressible/detail/primitive.hpp>
#include <krona/transport/detail/component_pack.hpp>
#include <krona/transport/viscous/detail/face_data.hpp>

namespace krona::transport::viscous::detail {

/// @brief Geometry of an inner face oriented from owner to neighbour.
/// @tparam R Floating-point type of the geometry metrics.
template<class R>
struct InnerGeometry {
    Vector<R> normal;     ///< Unit normal pointing from owner to neighbour.
    Vector<R> connection; ///< Displacement from the owner centroid to the neighbour centroid.
    Vector<R> skew;       ///< Displacement from the clamped interpolation point to the face centroid.
    R height = 0;         ///< Centre-to-centre distance projected onto the normal (connection.dot(normal)).
    R owner_weight = 0;   ///< Linear interpolation weight of the owner (the neighbour gets 1 - owner_weight).
};

/// @brief Borrows the device geometry and adjacency used by the owned-row kernels.
/// @tparam Space Kokkos memory space holding the mesh arrays.
template<class Space>
struct StencilData {
    using Index = mesh::device::detail::MeshArray<LocalIndex, Space, false>;    ///< Borrowed local-ID array.
    using Offset = mesh::device::detail::MeshArray<std::size_t, Space, false>;  ///< Borrowed cell-to-face offsets.
    using Metric = mesh::device::detail::MeshArray<GeometryReal, Space, false>; ///< Borrowed geometric array.

    Index owner, neighbour, faces;                           ///< Face owner/neighbour IDs and flattened cell-to-face list.
    Offset offsets;                                          ///< Start offset of each owned cell's face list, plus final end.
    Metric area, nx, ny, nz;                                 ///< Face areas and owner-to-neighbour unit normals.
    Metric cell_x, cell_y, cell_z, face_x, face_y, face_z;   ///< Cell and face centroid coordinates.

    /// @brief Computes normal, connection, skew displacement, projected height, and owner weight for an inner face.
    /// @tparam R Floating-point type of the returned metrics.
    /// @param face Local inner face index.
    /// @param left Owner cell index.
    /// @param right Neighbour cell index.
    /// @return `InnerGeometry<R>` (default-initialized with zero height if geometry is degenerate).
    template<class R>
    KOKKOS_INLINE_FUNCTION InnerGeometry<R> inner_geometry(std::size_t face, std::size_t left,
                                                           std::size_t right) const {
        const Vector<GeometryReal> n{nx(face), ny(face), nz(face)};
        const Vector<GeometryReal> d{cell_x(right) - cell_x(left), cell_y(right) - cell_y(left),
                                     cell_z(right) - cell_z(left)};
        const Vector<GeometryReal> xf{face_x(face) - cell_x(left), face_y(face) - cell_y(left),
                                      face_z(face) - cell_z(left)};
        // Clamp the projected base interpolation to the segment. The skew correction
        // then spans the full displacement from this point to the actual face centre.
        const auto height = d.dot(n);
        if (!positive(height)) return {};
        const auto fraction = Kokkos::max(GeometryReal{0},
            Kokkos::min(GeometryReal{1}, xf.dot(n) / height));
        return {math::cast<R>(n), math::cast<R>(d), math::cast<R>(xf - d * fraction),
                static_cast<R>(height), static_cast<R>(1 - fraction)};
    }
};

/// @brief Captures the mesh and connectivity views needed by inner viscous kernels.
/// @tparam Space Kokkos memory space shared by the mesh and connectivity.
/// @param mesh Device mesh view with cell/face geometry and owner/neighbour arrays.
/// @param connectivity `CellFaces` adjacency for the same mesh.
/// @return `StencilData` borrowing those views.
template<class Space>
auto stencil_data(mesh::device::MeshView<Space> mesh, mesh::device::AuxConnectivityView<Space> connectivity) {
    const auto& g = mesh.geometry;
    return StencilData<Space>{mesh.connectivity.face_owner, mesh.connectivity.face_neigh,
        connectivity.cell_faces, connectivity.cell_faces_offsets, g.face_area,
        g.face_normal_x, g.face_normal_y, g.face_normal_z, g.cell_centroid_x, g.cell_centroid_y,
        g.cell_centroid_z, g.face_centroid_x, g.face_centroid_y, g.face_centroid_z};
}

/// @brief Reads the `p, u, v, w, T` pack and gradients laid out as `3 * primitive + axis`.
/// @tparam Values Five-component primitive pack type.
/// @tparam Derivatives Fifteen-component gradient pack type.
template<class Values, class Derivatives>
struct Fields {
    Values values;           ///< Readable 5-component primitive pack `(p, u, v, w, T)`.
    Derivatives derivatives; ///< Readable 15-component gradient pack (`3 * primitive + axis`).

    /// @brief Reads one cell's primitive state in `R`.
    /// @tparam R Scalar type of the returned primitive state.
    /// @param cell Local cell index.
    /// @return Primitive state `(p, u, v, w, T)` at `cell`.
    template<class R>
    KOKKOS_INLINE_FUNCTION State<R> state(std::size_t cell) const {
        return compressible::detail::read_primitive<R>(values, cell);
    }

    /// @brief Reads one cell's velocity and temperature Cartesian gradients in `R`.
    /// @tparam R Scalar type of the returned gradients.
    /// @param cell Local cell index.
    /// @return Gradients of `u, v, w, T` at `cell`.
    template<class R>
    KOKKOS_INLINE_FUNCTION Gradients<R> gradients(std::size_t cell) const {
        return {gradient<R, 3>(cell), gradient<R, 6>(cell), gradient<R, 9>(cell), gradient<R, 12>(cell)};
    }

private:
    /// @brief Reads one scalar component using compile-time slot access when available.
    /// @tparam Component Zero-based gradient component index.
    /// @tparam R Scalar type of the returned value.
    /// @param cell Local cell index.
    /// @return Component value converted to `R`.
    template<std::size_t Component, class R>
    KOKKOS_INLINE_FUNCTION R read_derivative(std::size_t cell) const {
        if constexpr (requires { derivatives.template get<Component>(cell); })
            return static_cast<R>(derivatives.template get<Component>(cell));
        else
            return static_cast<R>(derivatives(cell, Component));
    }

    /// @brief Reads three consecutive gradient components starting at `First`.
    /// @tparam R Scalar type of the returned vector.
    /// @tparam First Compile-time index of the x-derivative component (`3*c`).
    /// @param cell Local cell index.
    /// @return Cartesian gradient vector `(d/dx, d/dy, d/dz)`.
    template<class R, std::size_t First>
    KOKKOS_INLINE_FUNCTION Vector<R> gradient(std::size_t cell) const {
        return {read_derivative<First, R>(cell), read_derivative<First + 1, R>(cell),
                read_derivative<First + 2, R>(cell)};
    }
};

} // namespace krona::transport::viscous::detail
