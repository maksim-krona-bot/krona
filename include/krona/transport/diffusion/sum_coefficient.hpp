#pragma once

#include <krona/transport/diffusion/validate_coefficient.hpp>

namespace krona::transport {

/// @brief Sums two independently sampled nonnegative face coefficients.
/// @tparam First,Second Providers accepting the same face context.
template<class First, class Second>
struct SumCoefficient {
    First first;   ///< First face contribution.
    Second second; ///< Second face contribution, which may vanish at a wall.

    /// @brief Checks the borrowed storage of both providers before submission.
    /// @tparam Exec Execution space accessing the coefficients.
    /// @tparam Space Memory space used by the device mesh.
    /// @param mesh Mesh defining face and cell ranges.
    template<class Exec, class Space>
    void validate(const mesh::device::MeshView<Space>& mesh) const {
        validate_face_coefficient<Exec>(mesh, first);
        validate_face_coefficient<Exec>(mesh, second);
    }

    /// @brief Propagates bad inputs before they can cancel against a positive contribution.
    /// @tparam Context Face geometry and indices accepted by both providers.
    /// @param c Face to sample.
    template<class Context>
    KOKKOS_INLINE_FUNCTION auto operator()(const Context& c) const {
        using R = std::common_type_t<ComputeReal, decltype(first(c)), decltype(second(c))>;
        const R a = static_cast<R>(first(c));
        if (!Kokkos::isfinite(a) || a < R{0}) return a;
        const R b = static_cast<R>(second(c));
        if (!Kokkos::isfinite(b) || b < R{0}) return b;
        return a + b;
    }
};

} // namespace krona::transport
