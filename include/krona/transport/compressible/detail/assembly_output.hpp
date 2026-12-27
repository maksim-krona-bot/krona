#pragma once

#include <krona/flow/flux.hpp>

namespace krona::transport::compressible::detail {

/// @brief Adds a scaled five-component flux into an accumulator array.
/// @tparam A Arithmetic type used for accumulation.
/// @tparam R Scalar type of the flux components.
/// @param sum Target accumulator in mass, x/y/z momentum, and energy order.
/// @param flux Flux contribution to add.
/// @param factor Scale factor (for example, signed face area).
template<class A, class R>
KOKKOS_INLINE_FUNCTION void accumulate_flux(Kokkos::Array<A, 5>& sum, flow::Flux<R> flux, A factor) {
    sum[0] += factor * static_cast<A>(flux.mass);
    sum[1] += factor * static_cast<A>(flux.momentum.x);
    sum[2] += factor * static_cast<A>(flux.momentum.y);
    sum[3] += factor * static_cast<A>(flux.momentum.z);
    sum[4] += factor * static_cast<A>(flux.energy);
}

} // namespace krona::transport::compressible::detail
