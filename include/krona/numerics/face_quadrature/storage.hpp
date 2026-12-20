#pragma once

#include <krona/execution/utils.hpp>
#include <krona/numerics/face_quadrature/host/mesh_rule.hpp>

namespace krona::numerics::face_quadrature {

/// @brief Reads prepared samples and the common mesh normal on the execution space.
/// @tparam Space Kokkos memory space holding the quadrature and normal arrays.
template<class Space>
struct PreparedRule {
    using memory_space = Space;
    using NormalArray = Kokkos::View<const GeometryReal*, Space, Kokkos::MemoryUnmanaged>;
    Kokkos::View<const std::size_t*, Space> offsets; ///< CSR row offsets indexed by local face ID.
    Kokkos::View<const Sample*, Space> points;       ///< Packed quadrature samples across all faces.
    NormalArray normal_x, normal_y, normal_z;        ///< Borrowed outward unit normal components per face.

    /// @brief Returns the number of local faces covered by the rule.
    /// @return Number of CSR rows (0 when offsets is empty).
    KOKKOS_INLINE_FUNCTION std::size_t size() const {
        return offsets.extent(0) == 0 ? 0 : offsets.extent(0) - 1;
    }

    /// @brief Returns the number of quadrature points for one face.
    /// @param face Zero-based local face index in [0, size()).
    /// @return Length of the face's CSR row.
    KOKKOS_INLINE_FUNCTION std::size_t point_count(std::size_t face) const {
        KOKKOS_ASSERT(face < size());
        return offsets(face + 1) - offsets(face);
    }

    /// @brief Returns one quadrature point combined with its face's unit normal.
    /// @param face Zero-based local face index in [0, size()).
    /// @param slot Quadrature slot in [0, point_count(face)).
    /// @return Point holding offset, outward unit normal, and area weight.
    KOKKOS_INLINE_FUNCTION Point point(std::size_t face, std::size_t slot) const {
        KOKKOS_ASSERT(face < size() && slot < point_count(face));
        const auto& sample = points(offsets(face) + slot);
        return {sample.offset, {normal_x(face), normal_y(face), normal_z(face)}, sample.weight};
    }
};

/// @brief Uploads rules once for a fixed geometry and face ordering.
/// @tparam Exec Kokkos execution space owning the uploaded quadrature storage.
template<class Exec>
class FaceQuadratureStorage {
    using Space = typename Exec::memory_space;
    Kokkos::View<std::size_t*, Space> offsets_; ///< Device CSR row offsets indexed by local face ID.
    Kokkos::View<Sample*, Space> points_;       ///< Device array of uploaded quadrature samples.

    /// @brief Copies a contiguous host vector into a matching device Kokkos view.
    /// @tparam View Destination Kokkos view type in Exec::memory_space.
    /// @tparam Input Contiguous host container exposing data() and size().
    /// @param exec Execution-space instance used for the deep copy.
    /// @param view Destination device view with matching extent.
    /// @param input Source host container.
    template<class View, class Input>
    static void upload(const Exec& exec, View view, const Input& input) {
        using Value = typename View::value_type;
        using HostView = Kokkos::View<const Value*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
        Kokkos::deep_copy(exec, view, HostView(input.data(), input.size()));
    }

public:
    /// @brief Copies the supplied data. The host arrays can be released once this returns.
    /// @param data Host quadrature offsets and packed samples built for the mesh.
    /// @param exec Execution-space instance used to allocate and upload the arrays.
    FaceQuadratureStorage(const FaceQuadratureData& data, const Exec& exec) {
        execution::require_kokkos();
        mpi::require(!data.offsets.empty() && data.offsets.front() == 0 &&
                     data.offsets.back() == data.points.size(), "Face quadrature: invalid point offsets");
        for (std::size_t f = 1; f < data.offsets.size(); ++f)
            mpi::require(data.offsets[f - 1] < data.offsets[f], "Face quadrature: invalid face row");

        execution::complete(exec, [&] {
            offsets_ = decltype(offsets_)(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                        "face_quadrature/offsets"), data.offsets.size());
            points_ = decltype(points_)(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                      "face_quadrature/points"), data.points.size());
            upload(exec, offsets_, data.offsets);
            upload(exec, points_, data.points);
        });
    }

    /// @brief Binds the owner normals from the device mesh geometry in the same face order.
    /// @tparam Geometry Face geometry type exposing face_normal_x, face_normal_y and face_normal_z.
    /// @param geometry Device mesh geometry matching this storage's face ordering.
    /// @return PreparedRule borrowing both this storage and the supplied normal arrays.
    /// @details Keep the normal arrays alive until kernels using the view complete.
    template<class Geometry>
    [[nodiscard]] PreparedRule<Space> view(const Geometry& geometry) const {
        const auto faces = offsets_.extent(0) - 1;
        mpi::require(geometry.face_normal_x.extent(0) == faces && geometry.face_normal_y.extent(0) == faces &&
                     geometry.face_normal_z.extent(0) == faces, "Face quadrature: missing mesh face normals");
        using Normals = typename PreparedRule<Space>::NormalArray;
        return {offsets_, points_, Normals{geometry.face_normal_x}, Normals{geometry.face_normal_y},
                Normals{geometry.face_normal_z}};
    }
};

} // namespace krona::numerics::face_quadrature
