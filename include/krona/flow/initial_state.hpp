#pragma once

#include <krona/mpi/error.hpp>
#include <krona/flow/detail/state_fields.hpp>
#include <krona/thermodynamics/state.hpp>

namespace krona::flow {

/// @brief Fills both owned state packs from one primitive state per cell.
/// @tparam Exec Execution space used by the destination packs and sampler.
/// @tparam Conserved Writable pack of owned density, momentum and energy density.
/// @tparam Primitives Writable pack of pressure, velocity and temperature, starting with owned cells.
/// @tparam EOS Device-copyable equation of state with a checked pressure-temperature conversion.
/// @tparam Initial Device-callable primitive state sampler.
/// @param exec Execution instance that runs initialization.
/// @param conserved Destination pack whose size sets the number of cells to initialize.
/// @param primitives Destination pack with room for at least the same owned cells.
/// @param eos Equation of state that supplies density and internal energy.
/// @param initial Sampler returning a thermal primitive state for an owned cell index.
/// @details Leaves ghost and boundary slots alone. Invalid or unrepresentable states abort the MPI job.
template<class Exec, class Conserved, class Primitives, class EOS, class Initial>
void initialize_from_primitive(const Exec& exec, Conserved conserved, Primitives primitives, EOS eos, Initial initial) {
    using Real = typename Conserved::value_type;
    using Storage = typename Primitives::value_type;
    using CellPolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

    mpi::require(primitives.size() >= conserved.size(), "Flow: primitive pack lacks owned cells");
    const auto primitive = detail::primitive_views(primitives);
    std::size_t invalid = 0;
    
    Kokkos::parallel_reduce("flow/initialize_from_primitive", CellPolicy(exec, 0, conserved.size()),
        KOKKOS_LAMBDA(std::size_t cell, std::size_t& bad) {
            const auto state = initial(cell);
            thermodynamics::AcousticState<Real> thermo;
            if (!detail::storable_primitive<Storage>(primitive, state) ||
                !eos.try_acoustic_from_pT(state.pressure, state.temperature, thermo)) {
                ++bad;
                return;
            }

            const auto value = krona::flow::to_conservative(thermo.density, state.velocity, thermo.internal_energy);
            if (!math::isfinite(value.momentum) || !(value.total_energy_density > Real{0}) ||
                !Kokkos::isfinite(value.total_energy_density)) {
                ++bad;
                return;
            }
            detail::store_conserved(conserved, cell, value);
            primitive.write(cell, state);
        }, invalid);
    mpi::require(invalid == 0, "Flow: nonphysical or unrepresentable initial state");
}

} // namespace krona::flow
