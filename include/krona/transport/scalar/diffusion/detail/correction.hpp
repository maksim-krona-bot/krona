#pragma once

#include <krona/numerics/gradient/correction.hpp>

#include <type_traits>

namespace krona::transport::scalar::diffusion::detail {

/// @brief True when `C` is a gradient correction policy rather than `NoCorrection`.
/// @tparam C Correction policy type passed to diffusion.
template<class C>
inline constexpr bool corrected = !std::is_same_v<std::remove_cvref_t<C>, numerics::gradient::NoCorrection>;

/// @brief Validates a gradient provider using its custom hook or optional metadata.
/// @tparam Exec Kokkos execution space that will read the gradients.
/// @tparam Gradients Gradient provider passed inside a correction policy.
/// @param gradients Provider instance to check.
/// @param count Number of local real cells the provider must cover.
/// @details A provider without `validate<Exec>()`, `memory_space`, or `size()` remains responsible
/// for its own storage and execution-space contracts.
template<class Exec, class Gradients>
void validate_gradients(const Gradients& gradients, std::size_t count) {
    if constexpr (requires { gradients.template validate<Exec>(count); }) {
        mpi::guarded([&] { gradients.template validate<Exec>(count); });
    } else {
        if constexpr (requires { typename Gradients::memory_space; })
            static_assert(Kokkos::SpaceAccessibility<Exec, typename Gradients::memory_space>::accessible);
        if constexpr (requires { gradients.size(); })
            mpi::require(gradients.size() >= count, "Scalar diffusion: gradient extent is too short");
    }
}

/// @brief Checks the cells read by an explicit correction, including custom providers.
/// @tparam Exec Execution space that will evaluate the correction.
/// @tparam Correction Policy with gradients or an optional storage check.
/// @param correction Correction to validate.
/// @param count Number of cells read by the caller.
template<class Exec, class Correction>
void validate_correction_data(const Correction& correction, std::size_t count) {
    if constexpr (corrected<Correction>) {
        if constexpr (requires { correction.gradients; })
            validate_gradients<Exec>(correction.gradients, count);
        else if constexpr (requires { correction.template validate<Exec>(count); })
            mpi::guarded([&] { correction.template validate<Exec>(count); });
    }
}

} // namespace krona::transport::scalar::diffusion::detail