#pragma once

#include <krona/flow/primitive.hpp>

namespace krona::transport::compressible::detail {

/// @brief Reads the p,u,v,w,T layout shared by compressible operators.
/// @tparam R Target floating-point type for the returned state.
/// @tparam Pack Readable five-component pack supporting operator()(cell, component).
/// @param values Pack containing primitive variables in (p, u, v, w, T) order.
/// @param cell Local cell or extended-field index.
/// @return flow::Primitive<R, true> loaded from values at cell.
template<class R, class Pack>
KOKKOS_INLINE_FUNCTION flow::Primitive<R, true> read_primitive(const Pack& values, std::size_t cell) {
    return {static_cast<R>(values(cell, 0)),
        {static_cast<R>(values(cell, 1)), static_cast<R>(values(cell, 2)), static_cast<R>(values(cell, 3))},
        static_cast<R>(values(cell, 4))};
}

} // namespace krona::transport::compressible::detail
