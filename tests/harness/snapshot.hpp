#pragma once

#include <Kokkos_Core.hpp>

#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace krona::test {

/// @brief Returns an independent host copy of `view` after draining work queued on `exec`.
/// @tparam Exec Kokkos execution space used to copy and fence.
/// @tparam View Kokkos view type readable from `Exec`.
/// @param exec Execution-space instance that owns prior writes to `view`.
/// @param view Source view (host, device, or rank-1 strided).
/// @return Newly allocated host mirror containing a snapshot of `view`.
template<class Exec, class View>
auto host_snapshot(const Exec& exec, const View& view) {
    if constexpr (View::rank == 1 && std::is_same_v<typename View::array_layout, Kokkos::LayoutStride>) {
        // Pack strided entries into a contiguous buffer before crossing memory spaces.
        using Value = typename View::non_const_value_type;
        Kokkos::View<Value*, typename View::memory_space> packed(
            Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "test/packed_snapshot"), view.extent(0));
        auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, packed);
        Kokkos::deep_copy(exec, packed, view);
        Kokkos::deep_copy(exec, host, packed);
        exec.fence("Test: packed host snapshot ready");
        return host;
    } else {
        auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, view);
        Kokkos::deep_copy(exec, host, view);
        exec.fence("Test: host snapshot ready");
        return host;
    }
}

/// @brief Allocates a rank-1 view in `Exec::memory_space`, uploads `values`, and fences `exec`.
/// @tparam T Element value type stored in the resulting view.
/// @tparam Exec Kokkos execution space used for allocation and upload.
/// @param exec Execution-space instance performing the copy.
/// @param label Kokkos allocation label for profiling and diagnostics.
/// @param values Host values to copy into the new view.
/// @return Populated rank-1 view ready for kernels on `exec`.
template<class T, class Exec>
auto upload_values(const Exec& exec, std::string_view label, std::span<const T> values) {
    using Space = typename Exec::memory_space;
    Kokkos::View<T*, Space> result(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string(label)), values.size());
    auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, result);
    for (std::size_t i = 0; i < values.size(); ++i)
        host(i) = values[i];
    Kokkos::deep_copy(exec, result, host);
    exec.fence("Test: uploaded input ready");
    return result;
}

/// @brief Convenience overload that uploads a brace-enclosed list of reference values.
/// @tparam T Element value type stored in the resulting view.
/// @tparam Exec Kokkos execution space used for allocation and upload.
/// @param exec Execution-space instance performing the copy.
/// @param label Kokkos allocation label for profiling and diagnostics.
/// @param values Brace-enclosed host values to copy into the new view.
/// @return Populated rank-1 view ready for kernels on `exec`.
template<class T, class Exec>
auto upload_values(const Exec& exec, std::string_view label, std::initializer_list<T> values) {
    return upload_values(exec, label, std::span<const T>(values.begin(), values.size()));
}

} // namespace krona::test
