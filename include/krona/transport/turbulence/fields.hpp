#pragma once

#include <krona/fields/pack.hpp>
#include <krona/math/vector3.hpp>
#include <krona/transport/detail/component_pack.hpp>

namespace krona::transport::turbulence {

/// @brief Borrows one scalar and one Cartesian gradient per transported variable.
/// @tparam Scalars Field pack of variables in model order.
/// @tparam Gradients Field pack of consecutive x,y,z triples in the same order.
/// @details Keep all fields alive and their halo and boundary entries current during use.
template<class Scalars, class Gradients>
struct VariableFields {
    static constexpr std::size_t equations = Scalars::components; ///< Number of transported variables.
    static_assert(Gradients::components == 3 * equations);
    Scalars scalars;                                              ///< Specific values, including any requested ghost or boundary slots.
    Gradients gradients;                                          ///< Gradients of the specific values.

    /// @brief Checks the prefixes used on the caller's execution space.
    /// @tparam Exec Execution space reading the fields.
    /// @param count Required entries, including any ghosts or boundary slots read by this kernel.
    template<class Exec>
    void validate(std::size_t count) const {
        transport::detail::validate_pack<Exec, equations, false>(scalars, count);
        transport::detail::validate_pack<Exec, 3 * equations, false>(gradients, count);
    }

    /// @brief Loads a scalar from its original stride in computation precision.
    /// @tparam I Model variable index.
    /// @tparam Real Local arithmetic precision.
    /// @param cell Local field entry.
    template<std::size_t I, class Real = ComputeReal>
    KOKKOS_INLINE_FUNCTION Real value(std::size_t cell) const {
        static_assert(I < equations);
        return static_cast<Real>(scalars.template get<I>(cell));
    }

    /// @brief Loads a Cartesian gradient in computation precision.
    /// @tparam I Model variable index.
    /// @tparam Real Local arithmetic precision.
    /// @param cell Local field entry.
    template<std::size_t I, class Real = ComputeReal>
    KOKKOS_INLINE_FUNCTION math::Vector3<Real> gradient(std::size_t cell) const {
        static_assert(I < equations);
        return {static_cast<Real>(gradients.template get<3*I>(cell)),
                static_cast<Real>(gradients.template get<3*I + 1>(cell)),
                static_cast<Real>(gradients.template get<3*I + 2>(cell))};
    }
};

} // namespace krona::transport::turbulence
