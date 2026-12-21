#pragma once

#include <krona/transport/transient/history.hpp>

#include <utility>

namespace krona::transport::transient::detail {

/// @brief Evaluates the physical-time diagonal using the current cell multiplier.
/// @tparam Real Arithmetic type of the coefficient.
/// @tparam Mass Device-callable provider of the current multiplier.
/// @tparam Flags Writable view of the batch diagnostics.
template<class Real, class Mass, class Flags>
struct PhysicalDiagonal {
    Real weight; ///< Derivative weight of the new time level, including inverse time.
    Mass mass;   ///< Multiplier at the new time level.
    Flags flags; ///< Flags used to report invalid multipliers.

    /// @brief Computes the physical-time diagonal coefficient of an owned cell.
    /// @param cell Local index of the owned cell.
    /// @return Leading weight times the cell multiplier (`weight * mass(cell)`).
    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t cell) const {
        return weight * read_mass<Real>(mass, cell, flags);
    }
};

/// @brief Adds a contribution to storage owned by this work item.
/// An invalid contribution or sum sets BadSystem and leaves this entry as it was.
/// @tparam Value Scalar type of the destination.
/// @tparam Real Arithmetic type of the contribution.
/// @tparam Flags Writable view of the batch diagnostics.
/// @param destination Matrix coefficient, RHS component or residual component to increment.
/// @param increment Contribution before conversion to destination precision.
/// @param flags Flags for the open batch.
template<class Value, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void add_checked(Value& destination, Real increment, Flags flags) {
    const auto value = static_cast<Value>(increment);
    const Value result = destination + value;
    if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(value) || !Kokkos::isfinite(result)) {
        flags.set(Diagnostic::BadSystem);
        return;
    }
    destination = result;
}

/// @brief Adds a positive coefficient times identity to one diagonal entry or block.
/// @tparam Real Arithmetic type of the coefficient.
/// @tparam Values Writable scalar matrix entries or BSR blocks.
/// @tparam Flags Writable view of the batch diagnostics.
/// @tparam C Component indices in block order.
/// @param values Native matrix storage.
/// @param entry Native index of the cell's diagonal entry or block.
/// @param coefficient Local diagonal contribution.
/// @param flags Flags for the open batch.
/// @param components Compile-time component indices, used to expand the block update.
/// @return Whether the index and positive coefficient permit assembly.
template<class Real, class Values, class Flags, std::size_t... C>
KOKKOS_INLINE_FUNCTION bool add_diagonal(const Values& values, std::size_t entry, Real coefficient,
                                         Flags flags,
                                         [[maybe_unused]] std::index_sequence<C...> components) {
    using Value = typename Values::non_const_value_type;
    const auto stored = static_cast<Value>(coefficient);
    if (entry >= values.extent(0) || !Kokkos::isfinite(coefficient) ||
        !Kokkos::isfinite(stored) || !(stored > Value{0})) {
        flags.set(Diagnostic::BadSystem);
        return false;
    }
    if constexpr (Values::rank == 1) add_checked(values(entry), coefficient, flags);
    else (add_checked(values(entry, C, C), coefficient, flags), ...);
    return true;
}

/// @brief Adds the known terms from accepted levels to all RHS components of one row.
/// @tparam Real Arithmetic type of the time term.
/// @tparam Rhs Writable component pack in owned-cell order.
/// @tparam History Accepted time levels ordered newest first.
/// @tparam Array Array holding the signed weight times multiplier for each accepted level.
/// @tparam Flags Writable view of the batch diagnostics.
/// @tparam C Component indices in equation order.
/// @param rhs Right-hand side to increment.
/// @param cell Local index of the owned cell.
/// @param history Field and multiplier descriptors for the accepted levels.
/// @param scales Precomputed -w[j]*m[j] for j >= 1.
/// @param flags Flags for the open batch.
/// @param components Compile-time indices of the RHS components.
template<class Real, class Rhs, class History, class Array, class Flags, std::size_t... C>
KOKKOS_INLINE_FUNCTION void add_history_rhs(const Rhs& rhs, std::size_t cell, const History& history,
                                            const Array& scales, Flags flags,
                                            [[maybe_unused]] std::index_sequence<C...> components) {
    (add_checked(rhs.template get<C>(cell), history.template rhs<C, 1, Real>(cell, scales, flags), flags), ...);
}

/// @brief Adds the negative time derivative for one residual component.
/// @tparam C Component index in equation order.
/// @tparam Real Arithmetic type of the time term.
/// @tparam Field Read-only component pack of candidate values.
/// @tparam Output Writable component pack of residual values.
/// @tparam History Accepted time levels ordered newest first.
/// @tparam Array Array holding the signed weight times multiplier for each accepted level.
/// @tparam Flags Writable view of the batch diagnostics.
/// @param field Candidate at the new time level.
/// @param output Residual to increment.
/// @param cell Local index of the owned cell.
/// @param diagonal Current time coefficient w[0]*m.
/// @param history Field and multiplier descriptors for the accepted levels.
/// @param scales Precomputed -w[j]*m[j] for j >= 1.
/// @param flags Flags for the open batch.
template<std::size_t C, class Real, class Field, class Output, class History, class Array, class Flags>
KOKKOS_INLINE_FUNCTION void add_residual_component(const Field& field, const Output& output, std::size_t cell,
                                                   Real diagonal, const History& history, const Array& scales,
                                                   Flags flags) {
    const Real value = static_cast<Real>(field.template get<C>(cell));
    if (!Kokkos::isfinite(value)) {
        flags.set(Diagnostic::BadState);
        return;
    }
    const Real residual = history.template rhs<C, 1, Real>(cell, scales, flags) - diagonal * value;
    add_checked(output.template get<C>(cell), residual, flags);
}

/// @brief Adds physical-time matrix and RHS contributions to one owned row.
/// @tparam Real Arithmetic type of the time term.
/// @tparam Values Writable scalar matrix entries or BSR blocks.
/// @tparam Entries View mapping each owned cell to its diagonal entry or block.
/// @tparam Rhs Writable component pack in owned-cell order.
/// @tparam Weights Derivative-weight array starting with the new-time weight.
/// @tparam Mass Device-callable provider of the new-time multiplier.
/// @tparam History Accepted time levels ordered newest first.
/// @tparam Flags Writable view of the batch diagnostics.
template<class Real, class Values, class Entries, class Rhs, class Weights, class Mass, class History, class Flags>
struct AddRows {
    Values values;   ///< Native matrix coefficients.
    Entries entries; ///< Owned-cell diagonal indices.
    Rhs rhs;         ///< Right-hand side to increment.
    Weights weights; ///< Derivative weights including inverse physical time.
    Mass mass;       ///< Multiplier at the new time level.
    History history; ///< Accepted inputs supplying the known RHS terms.
    Flags flags;     ///< Diagnostics for the open batch.

    /// @brief Writes the diagonal contribution and the accepted terms for this row.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        using Components = std::make_index_sequence<Rhs::components>;
        const Real diagonal = weights[0] * read_mass<Real>(mass, cell, flags);
        if (!add_diagonal(values, entries(cell), diagonal, flags, Components{})) return;

        Weights scales;
        history.template scales<Real, 1>(cell, weights, scales, flags);
        add_history_rhs<Real>(rhs, cell, history, scales, flags, Components{});
    }
};

/// @brief Adds just the local diagonal to one owned row.
/// @tparam Real Arithmetic type of the time term.
/// @tparam Components Number of variables updated together.
/// @tparam Values Writable scalar matrix entries or BSR blocks.
/// @tparam Entries View mapping each owned cell to its diagonal entry or block.
/// @tparam Coefficient Device-callable provider of the diagonal contribution.
/// @tparam Flags Writable view of the batch diagnostics.
template<class Real, int Components, class Values, class Entries, class Coefficient, class Flags>
struct AddJacobianRows {
    Values values;           ///< Native matrix coefficients.
    Entries entries;         ///< Owned-cell diagonal indices.
    Coefficient coefficient; ///< Local diagonal provider, e.g. for physical time or pseudo-time.
    Flags flags;             ///< Diagnostics for the open batch.

    /// @brief Adds the coefficient to this cell's scalar or block diagonal.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        add_diagonal(values, entries(cell), static_cast<Real>(coefficient(cell)),
                     flags, std::make_index_sequence<Components>{});
    }
};

/// @brief Adds the negative integrated time derivative to one owned residual row.
/// @tparam Real Arithmetic type of the time term.
/// @tparam Field Read-only component pack of candidate values.
/// @tparam Output Writable component pack of residual values.
/// @tparam Weights Derivative-weight array starting with the new-time weight.
/// @tparam Mass Device-callable provider of the new-time multiplier.
/// @tparam History Accepted time levels ordered newest first.
/// @tparam Flags Writable view of the batch diagnostics.
template<class Real, class Field, class Output, class Weights, class Mass, class History, class Flags>
struct ResidualRows {
    Field field;     ///< Candidate field at the new time level.
    Output output;   ///< Residual in owned-cell order.
    Weights weights; ///< Derivative weights including inverse physical time.
    Mass mass;       ///< Multiplier paired with the candidate field.
    History history; ///< Accepted inputs for the known part of the derivative.
    Flags flags;     ///< Diagnostics for the open batch.

    /// @brief Evaluates the time contribution across all components of this row.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const Real diagonal = weights[0] * read_mass<Real>(mass, cell, flags);
        Weights scales;
        history.template scales<Real, 1>(cell, weights, scales, flags);
        add_components(cell, diagonal, scales, std::make_index_sequence<Output::components>{});
    }

private:
    /// @brief Expands the residual update in component order.
    /// @tparam C Component indices in equation order.
    /// @param cell Local index of the owned cell.
    /// @param diagonal Current time coefficient w[0]*m.
    /// @param scales Precomputed -w[j]*m[j] for j >= 1.
    /// @param components Compile-time indices of the residual components.
    template<std::size_t... C>
    KOKKOS_INLINE_FUNCTION void add_components(std::size_t cell, Real diagonal, const Weights& scales,
                                                [[maybe_unused]] std::index_sequence<C...> components) const {
        (add_residual_component<C>(field, output, cell, diagonal, history, scales, flags), ...);
    }
};

/// @brief Copies one owned row into an accepted history slot.
/// @tparam Destination Writable component pack of the selected history slot.
/// @tparam Source Readable component pack of the accepted working field.
template<class Destination, class Source>
struct CopyOwnedRows {
    Destination destination; ///< History slot being published.
    Source source;           ///< Accepted field including the owned prefix.

    /// @brief Copies all owned values of this cell into history.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        copy_components(cell, std::make_index_sequence<Destination::components>{});
    }

private:
    /// @brief Copies components in their original storage type.
    /// @tparam C Component indices in field order.
    /// @param cell Local index of the owned cell.
    /// @param components Compile-time indices of the field components.
    template<std::size_t... C>
    KOKKOS_INLINE_FUNCTION void copy_components(std::size_t cell, [[maybe_unused]] std::index_sequence<C...> components) const {
        ((destination.template get<C>(cell) = source.template get<C>(cell)), ...);
    }
};

} // namespace krona::transport::transient::detail
