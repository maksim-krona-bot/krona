#pragma once

#include <krona/boundary/context.hpp>
#include <krona/transport/compressible/detail/primitive.hpp>
#include <krona/transport/detail/component_pack.hpp>
#include <krona/transport/viscous/detail/face_data.hpp>
#include <Kokkos_NumericTraits.hpp>

namespace krona::transport::viscous {

namespace detail {

/// @brief Converts a prescribed outward heat flux using conductivity at the owner state.
/// @tparam R Scalar type used for the flux and conductivity.
/// @tparam Properties Molecular property model returning thermal conductivity.
/// @param heat Prescribed outward heat flux per unit area (`q_n = -lambda * dT/dn`).
/// @param owner Owner cell primitive state `(p, u, v, w, T)`.
/// @param properties Property model evaluated at `owner`.
/// @return Outward normal temperature gradient `dT/dn`, or quiet NaN if conductivity is unusable.
template<class R, class Properties>
KOKKOS_INLINE_FUNCTION R wall_temperature_gradient(R heat, State<R> owner, const Properties& properties) {
    if (heat == R{0}) return R{0};
    if (!valid(owner)) return Kokkos::quiet_NaN_v<R>;
    const auto coefficients = properties.template evaluate<R>(owner);
    if (!coefficients.valid() || !positive(coefficients.thermal_conductivity))
        return Kokkos::quiet_NaN_v<R>;
    return -heat / coefficients.thermal_conductivity;
}

} // namespace detail

/// @brief Adapts the property model to physical boundary-slot preparation.
/// @tparam Values Readable five-component field pack ordered as `p, u, v, w, T`.
/// @tparam Properties Molecular viscosity and conductivity model used by the viscous operator.
/// @details The thermal trace for a prescribed flux uses conductivity at the owner cell.
/// The energy equation uses the prescribed heat flux directly.
template<class Values, class Properties>
struct WallHeatFlux {
    Values values;         ///< Primitive field pack read at the owner cell.
    Properties properties; ///< Property model providing thermal conductivity at the owner state.

    /// @brief Converts a prescribed outward heat flux to an outward normal temperature gradient.
    /// @tparam R Scalar type used for the context, flux, and returned derivative.
    /// @param context Boundary face context providing the owner cell index.
    /// @param heat Prescribed outward heat flux per unit area.
    /// @return Outward normal temperature gradient `dT/dn` at the owner cell state.
    template<class R>
    KOKKOS_INLINE_FUNCTION R normal_gradient(const boundary::FaceContext<R>& context, R heat) const {
        const std::size_t cell = static_cast<std::size_t>(context.owner);
        const auto q = compressible::detail::read_primitive<R>(values, cell);
        return detail::wall_temperature_gradient(heat, q, properties);
    }
};

} // namespace krona::transport::viscous
