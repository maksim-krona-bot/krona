#pragma once

#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/reconstruction/geometry.hpp>

namespace krona::numerics::reconstruction {

/// @brief Borrows the mesh arrays used to build face-side descriptors.
/// @tparam Space Memory space holding the mesh arrays.
/// @tparam Real Arithmetic type of the mesh-side geometry, usually GeometryReal.
/// @details Construct from a validated mesh and keep its storage alive until all readers finish.
/// Physical-face values, when used, start at n_cells in mesh face order.
template <class Space, class Real = GeometryReal>
class StencilData {
    template <class T>
    using Array = Kokkos::View<const T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    Array<LocalIndex> owners_, neighbours_;                          ///< Face owner and neighbour cell IDs.
    Array<GeometryReal> cx_, cy_, cz_, fx_, fy_, fz_, nx_, ny_, nz_; ///< Cell/face centroids and outward unit normals.
    std::size_t owned_, cells_, inner_, faces_;                      ///< Owned cell, total cell, inner face and total face counts.

public:
    using memory_space = Space;
    using real_type = Real;

    /// @brief Borrows the face-to-cell connectivity, centroids and face normals from mesh.
    /// @param mesh Validated device mesh view with grouped faces and geometry.
    explicit StencilData(mesh::device::MeshView<Space> mesh)
        : owners_(mesh.connectivity.face_owner), neighbours_(mesh.connectivity.face_neigh),
          cx_(mesh.geometry.cell_centroid_x), cy_(mesh.geometry.cell_centroid_y), cz_(mesh.geometry.cell_centroid_z),
          fx_(mesh.geometry.face_centroid_x), fy_(mesh.geometry.face_centroid_y), fz_(mesh.geometry.face_centroid_z),
          nx_(mesh.geometry.face_normal_x), ny_(mesh.geometry.face_normal_y), nz_(mesh.geometry.face_normal_z),
          owned_(static_cast<std::size_t>(mesh.sizes.n_own)), cells_(static_cast<std::size_t>(mesh.sizes.n_cells)),
          inner_(static_cast<std::size_t>(mesh.sizes.n_inner_faces)), faces_(static_cast<std::size_t>(mesh.sizes.n_faces)) {
        using mesh::device::MeshData;
        const auto& sizes = mesh.sizes;
        mpi::require(sizes.faces_grouped &&
                     mesh.has(MeshData::FaceCells | MeshData::CellGeometry | MeshData::FaceGeometry) &&
                     sizes.n_own >= 0 && sizes.n_cells >= sizes.n_own &&
                     sizes.n_inner_faces >= 0 && sizes.n_faces >= sizes.n_inner_faces,
                     "Reconstruction: incompatible mesh stencil");
        mpi::require(mesh.connectivity.face_owner.extent(0) >= faces_ &&
                     mesh.connectivity.face_neigh.extent(0) >= faces_ &&
                     cx_.extent(0) >= cells_ && cy_.extent(0) >= cells_ && cz_.extent(0) >= cells_ &&
                     fx_.extent(0) >= faces_ && fy_.extent(0) >= faces_ && fz_.extent(0) >= faces_ &&
                     nx_.extent(0) >= faces_ && ny_.extent(0) >= faces_ && nz_.extent(0) >= faces_,
                     "Reconstruction: missing mesh stencil arrays");
    }

    /// @brief Returns the number of interior faces (first boundary face index).
    /// @return Inner face count.
    KOKKOS_INLINE_FUNCTION std::size_t inner_face_count() const { return inner_; }

    /// @brief Returns the owner cell ID of a local face.
    /// @param face Local face index in [0, faces_).
    /// @return Local owner cell index.
    KOKKOS_INLINE_FUNCTION std::size_t owner(std::size_t face) const {
        KOKKOS_ASSERT(face < faces_);
        return static_cast<std::size_t>(owners_(face));
    }

    /// @brief Returns the neighbour cell ID of an interior face.
    /// @param face Local interior face index in [0, inner_).
    /// @return Local neighbour cell index.
    KOKKOS_INLINE_FUNCTION std::size_t neighbour(std::size_t face) const {
        KOKKOS_ASSERT(face < inner_);
        return static_cast<std::size_t>(neighbours_(face));
    }

    /// @brief Returns the adjacent owned cell ID of a physical boundary face.
    /// @param face Local boundary face index in [inner_, faces_).
    /// @return Local owner cell index.
    KOKKOS_INLINE_FUNCTION std::size_t boundary_cell(std::size_t face) const {
        KOKKOS_ASSERT(face >= inner_);
        return owner(face);
    }

    /// @brief Returns the extended value-field index storing a boundary face's sample.
    /// @param face Local boundary face index in [inner_, faces_).
    /// @return Index cells_ + (face - inner_).
    KOKKOS_INLINE_FUNCTION std::size_t boundary_sample(std::size_t face) const {
        KOKKOS_ASSERT(face >= inner_ && face < faces_);
        return cells_ + (face - inner_);
    }

    /// @brief Returns the centroid coordinates of a local cell.
    /// @param cell Local cell index.
    /// @return Cell centroid converted to Vector<Real>.
    KOKKOS_INLINE_FUNCTION Vector<Real> cell_centre(std::size_t cell) const {
        return {static_cast<Real>(cx_(cell)), static_cast<Real>(cy_(cell)), static_cast<Real>(cz_(cell))};
    }

    /// @brief Returns the centroid coordinates of a local face.
    /// @param face Local face index.
    /// @return Face centroid converted to Vector<Real>.
    KOKKOS_INLINE_FUNCTION Vector<Real> face_centre(std::size_t face) const {
        return {static_cast<Real>(fx_(face)), static_cast<Real>(fy_(face)), static_cast<Real>(fz_(face))};
    }

    /// @brief Returns the outward unit normal of a local face.
    /// @param face Local face index.
    /// @return Unit normal converted to Vector<Real>.
    KOKKOS_INLINE_FUNCTION Vector<Real> face_normal(std::size_t face) const {
        return {static_cast<Real>(nx_(face)), static_cast<Real>(ny_(face)), static_cast<Real>(nz_(face))};
    }

    /// @brief Inner faces can read any local or ghost base cell.
    /// @return Required StencilExtents for interior faces.
    StencilExtents inner_extents() const {
        return {inner_ == 0 ? 0 : cells_};
    }

    /// @brief Physical faces have owned bases. A line scheme also reads boundary values.
    /// @param samples True when boundary sample entries after n_cells are also read.
    /// @return Required StencilExtents for boundary faces.
    StencilExtents boundary_extents(bool samples = false) const {
        if (inner_ == faces_)
            return {};
        return {owned_, samples ? cells_ + (faces_ - inner_) : 0};
    }
};

} // namespace krona::numerics::reconstruction
