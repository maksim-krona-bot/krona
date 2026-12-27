#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace krona::solvers::detail {

/// @brief Applies a delta-form linear solution `q <- q + dq` on owned cells.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Field Writable rank-one field view.
/// @tparam Delta Readable rank-one linear solution component view.
/// @tparam Flags Writable device diagnostic flags.
template<class Real, class Field, class Delta, class Flags>
struct AddDeltaUpdateKernel {
    Field field; ///< Owned field updated in place.
    Delta delta; ///< Delta solution column from `linalg::Solver`.
    Flags flags; ///< Batch diagnostics.
    typename Flags::slot_type invalid_update; ///< Flag for a nonfinite or unrepresentable update.

    /// @brief Updates owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Storage = typename Field::non_const_value_type;
        const Real updated = static_cast<Real>(field(i)) + static_cast<Real>(delta(i));
        const Storage stored = static_cast<Storage>(updated);
        if (!Kokkos::isfinite(updated) || !Kokkos::isfinite(stored)) {
            flags.set(invalid_update);
            return;
        }
        field(i) = stored;
    }
};

} // namespace krona::solvers::detail
