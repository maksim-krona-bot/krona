#pragma once

#include <krona/mpi/error.hpp>
#include <krona/solvers/flow/detail/state.hpp>

namespace krona::solvers::flow {

/// @brief Fills both owned state packs from one primitive state per cell.
/// @param initial Device-callable sampler returning Primitive<Real, true> for an owned cell index.
template<class Exec, class Conserved, class Primitives, class EOS, class Initial>
void initialize_from_primitive(const Exec& exec, Conserved conserved, Primitives primitives, EOS eos, Initial initial) {
    using Real = typename Conserved::value_type;
    using Storage = typename Primitives::value_type;
    using CellPolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    mpi::require(primitives.size() >= conserved.size(), "Steady flow: primitive pack lacks owned cells");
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
    mpi::require(invalid == 0, "Steady flow: nonphysical or unrepresentable initial state");
}

} // namespace krona::solvers::flow
