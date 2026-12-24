#pragma once

#include <krona/transport/transient/detail/validation.hpp>

#include <cstddef>

namespace krona::solvers::scalar::detail {

/// @brief Stores the integrated cell mass used by the current time layer.
/// @tparam Real Arithmetic type of the time operator.
/// @tparam Mass Device callable that returns the mass of an owned cell.
/// @tparam Values Writable rank-one view of owned cell masses.
template<class Real, class Mass, class Values>
struct SampleMass {
    Mass mass;     ///< Supplies the current cell mass.
    Values values; ///< Receives the mass in owned-cell order.

    /// @brief Evaluates and stores the mass of one owned cell.
    /// @param cell Local owned-cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        values(cell) = transport::transient::detail::mass_value<Real>(mass, cell);
    }
};

/// @brief Relaxes the owned scalar towards the solution of the frozen linear system.
/// @tparam Real Arithmetic type of the update.
/// @tparam Storage Value type of the scalar field.
/// @tparam Field Writable scalar component view.
/// @tparam Candidate Read-only linear solution view with one column.
template<class Real, class Storage, class Field, class Candidate>
struct RelaxSolution {
    Field field;          ///< Scalar before and after the update.
    Candidate candidate;  ///< Linear solution in owned-cell order.
    Real relaxation;      ///< Fraction of the correction to apply.

    /// @brief Updates the scalar in one owned cell.
    /// @param cell Local owned-cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const Real old = static_cast<Real>(field(cell));
        field(cell) = static_cast<Storage>(old + relaxation * (static_cast<Real>(candidate(cell, 0)) - old));
    }
};

} // namespace krona::solvers::scalar::detail
