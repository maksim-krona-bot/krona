#pragma once

#include <krona/boundary/detail/kernels.hpp>
#include <krona/boundary/patch_range.hpp>

#include <cmath>
#include <type_traits>

namespace krona::boundary {

/// @brief Submits a typed kernel for each nonempty patch in a boundary traversal.
/// @tparam Boundary Host object providing geometry_view(), execution_space() and for_each_patch().
/// @tparam Sink Device callable taking (FaceContext<Real>, concrete condition).
/// @param boundary Source of patch bindings and mesh geometry.
/// @param sink Callback copied into each kernel. Its storage must survive completion.
/// @param time Physical time at which to sample the boundary.
/// @param label Kernel name for profiling.
template<class Boundary, class Sink>
void for_each_face_async(const Boundary& boundary, Sink sink, typename Boundary::real_type time = 0,
                         const char* label = "boundary/for_each_face") {
    using Real = typename Boundary::real_type;
    using Exec = std::remove_cvref_t<decltype(boundary.execution_space())>;
    using Space = typename std::remove_cvref_t<decltype(boundary.geometry_view())>::memory_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible);
    static_assert(std::is_floating_point_v<Real>);
    mpi::require(std::isfinite(time), "Boundary: time must be finite");
    boundary.for_each_patch([&](PatchRange range, const auto& condition) {
        using C = std::remove_cvref_t<decltype(condition)>;
        Kokkos::parallel_for(label, Range(boundary.execution_space(), range.begin, range.end),
                             detail::ForEachFace<Space, Real, Sink, C>{boundary.geometry_view(), sink, condition, time});
    });
}

} // namespace krona::boundary
