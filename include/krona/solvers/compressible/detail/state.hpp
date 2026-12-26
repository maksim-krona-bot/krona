#pragma once

#include <krona/flow/detail/state_fields.hpp>
#include <krona/thermodynamics/state.hpp>

namespace krona::solvers::compressible::detail {

/// @brief Applies a cell-major conservative increment and recovers the matching primitives.
/// @tparam Real Arithmetic type of the state and increment.
/// @tparam Storage Value type of the primitive field.
/// @tparam Exec Execution space of the update.
/// @tparam Conserved Writable owned conservative pack.
/// @tparam Increment Device view of the cell-major linear correction.
/// @tparam Views Writable thermal primitive field binding.
/// @tparam EOS Equation of state that recovers pressure and temperature.
/// @param exec Execution instance for the update.
/// @param conserved Owned conservative state to update.
/// @param increment Five correction entries per owned cell in conservative order.
/// @param primitive Primitive fields to update.
/// @param eos Equation of state shared by both states.
/// @param relaxation Multiplier applied to the correction.
template<class Real, class Storage, class Exec, class Conserved, class Increment, class Views, class EOS>
void update_state(const Exec& exec, Conserved conserved, Increment increment, Views primitive, EOS eos,
                  Real relaxation) {
    using CellPolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    std::size_t invalid = 0;
    Kokkos::parallel_reduce("compressible_solver/update", CellPolicy(exec, 0, conserved.size()),
        KOKKOS_LAMBDA(std::size_t cell, std::size_t& bad) {
            const auto first = 5 * cell;
            const krona::flow::Conservative<Real> delta{static_cast<Real>(increment(first, 0)),
                {static_cast<Real>(increment(first + 1, 0)), static_cast<Real>(increment(first + 2, 0)),
                 static_cast<Real>(increment(first + 3, 0))}, static_cast<Real>(increment(first + 4, 0))};
            const auto next = krona::flow::detail::load_conserved(conserved, cell) + delta * relaxation;
            krona::flow::InternalEnergyState<Real> state;
            thermodynamics::AcousticState<Real> thermo;
            if (!krona::flow::try_split_conservative(next, state) ||
                !eos.try_acoustic_from_rhoe(state.density, state.internal_energy, thermo)) {
                ++bad;
                return;
            }

            const krona::flow::Primitive<Real, true> q{thermo.pressure, state.velocity, thermo.temperature};
            if (!krona::flow::detail::storable_primitive<Storage>(primitive, q)) {
                ++bad;
                return;
            }
            krona::flow::detail::store_conserved(conserved, cell, next);
            primitive.write(cell, q);
        }, invalid);
    mpi::require(invalid == 0, "Steady flow: update produced a nonphysical or unrepresentable state");
}

} // namespace krona::solvers::compressible::detail
