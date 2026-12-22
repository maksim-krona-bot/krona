#pragma once

#include <krona/linalg/trilinos/types.hpp>

namespace krona::linalg::detail {

// Both matrix types expose flat values in native graph order. These overloads let
// the precision conversion copy those values without depending on the native accessor names.

/// @brief Returns a read-only flat device view of a `Tpetra::CrsMatrix`'s coefficients.
/// @tparam S Matrix scalar type.
/// @tparam L Local ordinal type.
/// @tparam G Global ordinal type.
/// @tparam N Tpetra node type.
/// @param matrix Source native CSR matrix.
/// @return Read-only device view in native graph order.
template<class S, class L, class G, class N>
auto read_coefficients(const Tpetra::CrsMatrix<S, L, G, N>& matrix)
{ return matrix.getLocalValuesDevice(Tpetra::Access::ReadOnly); }

/// @brief Returns a write-only flat device view of a `Tpetra::CrsMatrix`'s coefficients.
/// @tparam S Matrix scalar type.
/// @tparam L Local ordinal type.
/// @tparam G Global ordinal type.
/// @tparam N Tpetra node type.
/// @param matrix Destination native CSR matrix.
/// @return Overwrite-all device view in native graph order (skips syncing old host data).
template<class S, class L, class G, class N>
auto overwrite_coefficients(Tpetra::CrsMatrix<S, L, G, N>& matrix)
{ return matrix.getLocalValuesDevice(Tpetra::Access::OverwriteAll); }

/// @brief Returns a read-only flat device view of a `Tpetra::BlockCrsMatrix`'s coefficients.
/// @tparam S Matrix scalar type.
/// @tparam L Local ordinal type.
/// @tparam G Global ordinal type.
/// @tparam N Tpetra node type.
/// @param matrix Source native BSR matrix.
/// @return Read-only device view in native block order.
template<class S, class L, class G, class N>
auto read_coefficients(const Tpetra::BlockCrsMatrix<S, L, G, N>& matrix)
{ return matrix.getValuesDevice(); }

/// @brief Returns a mutable flat device view of a `Tpetra::BlockCrsMatrix`'s coefficients.
/// @details Trilinos 17.2.1 uses `ReadWrite` internally, so old host values may still sync to device.
/// @tparam S Matrix scalar type.
/// @tparam L Local ordinal type.
/// @tparam G Global ordinal type.
/// @tparam N Tpetra node type.
/// @param matrix Destination native BSR matrix.
/// @return Mutable device view in native block order.
template<class S, class L, class G, class N>
auto overwrite_coefficients(Tpetra::BlockCrsMatrix<S, L, G, N>& matrix) {
    // Trilinos 17.2.1 uses ReadWrite here, so it may sync the old host values first.
    return matrix.getValuesDeviceNonConst();
}

} // namespace krona::linalg::detail
