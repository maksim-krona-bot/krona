#pragma once

#include <krona/mpi/error.hpp>
#include <Kokkos_Core.hpp>

#include <cstddef>

namespace krona::halo::detail {

/// @brief Always false, so a static_assert inside a template only fails when instantiated.
/// @tparam T Unused type that delays evaluating the assertion until instantiation.
template<class T> inline constexpr bool unsupported = false;

/// @brief Picks the host memory space used for MPI staging buffers.
/// @tparam Exec Kokkos execution space that copies data between device and staging buffers.
/// @details Uses regular HostSpace by default; CUDA and HIP use pinned host memory instead.
template<class Exec> struct StagingSpace { using type = Kokkos::HostSpace; };
#ifdef KOKKOS_ENABLE_CUDA
/// @brief Uses pinned host memory for staging copies with CUDA.
template<> struct StagingSpace<Kokkos::Cuda> { using type = Kokkos::CudaHostPinnedSpace; };
#endif
#ifdef KOKKOS_ENABLE_HIP
/// @brief Uses pinned host memory for staging copies with HIP.
template<> struct StagingSpace<Kokkos::HIP> { using type = Kokkos::HIPHostPinnedSpace; };
#endif

/// @brief One neighbor's slice inside the send or receive cell map.
struct Segment {
    std::size_t offset = 0; ///< Starting slot in the map, in cells.
    std::size_t count = 0;  ///< Number of cells in this slice.
};

} // namespace krona::halo::detail