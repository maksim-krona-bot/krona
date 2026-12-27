#pragma once

#include <krona/mesh/device/mesh_view.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace krona::mesh::device::validation {

/// @brief Checks whether a bitmask contains every requested flag.
/// @tparam Mask Flag enum shared by both arguments, such as `MeshData` or `AuxConnType`.
/// @param mask Available flags.
/// @param flags Required flags.
/// @return True when all bits in `flags` are set in `mask`.
template <class Mask>
KOKKOS_INLINE_FUNCTION constexpr bool has(Mask mask, Mask flags) noexcept {
    return (static_cast<std::uint64_t>(mask) & static_cast<std::uint64_t>(flags)) ==
           static_cast<std::uint64_t>(flags);
}

/// @brief Tolerances used by face-geometry validation checks.
struct Tolerance {
    GeometryReal relative = GeometryReal{64} * std::numeric_limits<GeometryReal>::epsilon();        ///< Relative tolerance for metric comparisons and absolute bound for weights in `[0, 1]`.
    GeometryReal normal_absolute = GeometryReal{64} * std::numeric_limits<GeometryReal>::epsilon(); ///< Maximum allowed deviation of squared normal length from `1`.
};

namespace detail {

/// @brief Checks that a stored geometry scalar is finite and strictly positive.
/// @param x Value to check.
/// @return True when `x` is finite and greater than zero.
KOKKOS_INLINE_FUNCTION bool positive(GeometryReal x) { return Kokkos::isfinite(x) && x > 0; }

/// @brief Checks that all three components of a stored vector are finite.
/// @param x x-component.
/// @param y y-component.
/// @param z z-component.
/// @return True when `x`, `y`, and `z` are all finite.
KOKKOS_INLINE_FUNCTION bool finite3(GeometryReal x, GeometryReal y, GeometryReal z) {
    return Kokkos::isfinite(x) && Kokkos::isfinite(y) && Kokkos::isfinite(z);
}

/// @brief Returns the larger of two `GeometryReal` values without host-only library calls.
/// @param a First value.
/// @param b Second value.
/// @return `a` if `a > b`, otherwise `b`.
KOKKOS_INLINE_FUNCTION GeometryReal max(GeometryReal a, GeometryReal b) { return a > b ? a : b; }

/// @brief Compares two finite metrics within a relative tolerance scaled by their larger magnitude.
/// @param a First metric value.
/// @param b Second metric value.
/// @param tolerance Nonnegative relative tolerance.
/// @return True when both values are finite and `|a - b| <= tolerance * max(|a|, |b|)`.
KOKKOS_INLINE_FUNCTION bool close(GeometryReal a, GeometryReal b, GeometryReal tolerance) {
    return Kokkos::isfinite(a) && Kokkos::isfinite(b) &&
           Kokkos::abs(a - b) <= tolerance * max(Kokkos::abs(a), Kokkos::abs(b));
}

/// @brief Checks that a stored vector is finite and has at least one nonzero component.
/// @param x x-component.
/// @param y y-component.
/// @param z z-component.
/// @return True when all components are finite and `max(|x|, |y|, |z|) > 0`.
KOKKOS_INLINE_FUNCTION bool nonzero3(GeometryReal x, GeometryReal y, GeometryReal z) {
    return finite3(x, y, z) && max(Kokkos::abs(x), max(Kokkos::abs(y), Kokkos::abs(z))) > 0;
}

/// @brief Validates local mesh entity counts and grouped-face range ordering on the host.
/// @param s Mesh sizes descriptor to inspect before indexing device arrays.
/// @return True when all counts are nonnegative and follow owned/total and grouped-face bounds.
inline bool valid_sizes(const MeshSizes& s) {
    return s.n_own >= 0 && s.n_cells >= s.n_own && s.n_nodes_own >= 0 && s.n_nodes >= s.n_nodes_own &&
           s.n_faces >= 0 &&
           (!s.faces_grouped || (s.n_internal_faces >= 0 && s.n_inner_faces >= s.n_internal_faces &&
                                 s.n_faces >= s.n_inner_faces));
}

/// @brief Checks that validation tolerances are finite and nonnegative.
/// @param t Tolerance bundle to validate.
/// @return True when both `relative` and `normal_absolute` are finite and `>= 0`.
inline bool valid_tolerance(Tolerance t) {
    return Kokkos::isfinite(t.relative) && t.relative >= 0 && Kokkos::isfinite(t.normal_absolute) &&
           t.normal_absolute >= 0;
}

/// @brief Runs a Kokkos reduction over `[0, count)` and returns the accumulated failure count.
/// @tparam Exec Kokkos execution space used for the reduction.
/// @tparam Kernel Functor with `operator()(std::size_t, std::size_t&) const` incrementing failures.
/// @param label Kokkos kernel label.
/// @param exec Execution-space instance running the reduction.
/// @param count Number of items to inspect (returns `0` immediately when zero).
/// @param kernel Validation functor to invoke.
/// @return Total failure count returned synchronously to the host.
template <class Exec, class Kernel>
std::size_t reduce(const char* label, const Exec& exec, std::size_t count, Kernel kernel) {
    std::size_t bad = 0;
    if (count != 0)
        Kokkos::parallel_reduce(
            label, Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>(exec, 0, count), kernel, bad);
    return bad;
}
} // namespace detail

} // namespace krona::mesh::device::validation
