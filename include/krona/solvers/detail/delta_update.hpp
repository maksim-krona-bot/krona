#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace krona::solvers::detail {

/// @brief Leaves a signed scalar free to cross zero.
struct Unconstrained {
    /// @brief Keeps the whole proposed value.
    /// @tparam Real Type used for the update.
    /// @param cell,old Unused cell index and previous value.
    /// @param proposed Value after relaxation.
    /// @return The proposed value unchanged.
    template<class Real>
    KOKKOS_INLINE_FUNCTION Real operator()([[maybe_unused]] std::size_t cell,
                                           [[maybe_unused]] Real old, Real proposed) const { return proposed; }
};

/// @brief Adds the relaxed increment and applies any bounds chosen for this field.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Field Writable rank-one field view.
/// @tparam Delta Readable rank-one linear solution component view.
/// @tparam Flags Writable device diagnostic flags.
/// @tparam Constraint Device function that takes the cell, old value and proposed value.
template<class Real, class Field, class Delta, class Flags, class Constraint = Unconstrained>
struct AddDeltaUpdateKernel {
    Field field;                                  ///< Owned field updated in place.
    Delta delta;                                  ///< Delta solution column from `linalg::Solver`.
    Flags flags;                                  ///< Batch diagnostics.
    typename Flags::slot_type invalid_update;     ///< Flag for a nonfinite or unrepresentable update.

    Real relaxation = Real{1};                    ///< Fraction of the increment to apply.
    [[no_unique_address]] Constraint constrain{}; ///< Optional bounds for this unknown.

    /// @brief Updates owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Storage = typename Field::non_const_value_type;
        const Real old = static_cast<Real>(field(i));
        const Real candidate = old + relaxation * static_cast<Real>(delta(i));
        // A bound must never hide an overflow in the solve.
        if (!Kokkos::isfinite(candidate)) {
            flags.set(invalid_update);
            return;
        }
        const Real updated = static_cast<Real>(constrain(i, old, candidate));
        const Storage stored = static_cast<Storage>(updated);
        if (!Kokkos::isfinite(updated) || !Kokkos::isfinite(stored)) {
            flags.set(invalid_update);
            return;
        }
        field(i) = stored;
    }
};

} // namespace krona::solvers::detail
