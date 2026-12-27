#pragma once

#include <krona/execution/utils.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>

#include <string>
#include <type_traits>
#include <vector>

namespace krona::mesh::device::detail {

/// @brief Shares the borrow-or-copy transfer path between base and auxiliary storage.
/// @tparam Exec Kokkos execution space used for allocations and copies. When its memory space is
/// exactly `Kokkos::HostSpace`, views borrow the host vectors without allocating copies.
template <class Exec>
struct ArrayTransfer {
    using memory_space = typename Exec::memory_space;                                     ///< Target memory space for attached views and owned buffers.
    static constexpr bool borrows_host = std::is_same_v<memory_space, Kokkos::HostSpace>; ///< True when arrays are borrowed directly from host vectors.

    /// @brief Borrows a host vector or allocates a device buffer and enqueues a copy from it.
    /// @tparam T Element type of the source vector and destination Kokkos views.
    /// @param view Read-only unmanaged view updated to point at the borrowed source or owned buffer.
    /// @param buffer Managed buffer receiving a copy outside `Kokkos::HostSpace`; unused when borrowing.
    /// @param source Host vector supplying the data; must stay alive while borrowed or until `finish()`.
    /// @param label Allocation label passed to Kokkos for device buffers.
    /// @param exec Execution-space instance used for allocation and `deep_copy`.
    template <class T>
    static void attach(MeshArray<T, memory_space, false>& view, MeshArray<T, memory_space, true>& buffer,
                       const std::vector<T>& source, const char* label, const Exec& exec) {
        if constexpr (borrows_host) {
            view = MeshArray<T, memory_space, false>(source.data(), source.size());
        } else {
            if (source.empty())
                return;
            buffer = MeshArray<T, memory_space, true>(
                Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string(label)), source.size());
            const MeshArray<T, Kokkos::HostSpace, false> host(source.data(), source.size());
            Kokkos::deep_copy(exec, buffer, host);
            view = buffer;
        }
    }

    /// @brief Waits for queued device uploads to complete; no-op when borrowing host memory.
    /// @param exec Execution-space instance on which the uploads were submitted.
    static void finish(const Exec& exec) {
        if constexpr (!borrows_host) exec.fence("KRONA mesh upload complete");
    }
};

} // namespace krona::mesh::device::detail
