#pragma once

#include <krona/numerics/riemann/types.hpp>
#include <krona/flow/state_jacobian.hpp>
#include <cstddef>

namespace krona::numerics::riemann {

/// @brief Differentiates physical_flux() at one state using a precomputed `dW/dU` Jacobian.
/// @tparam R Scalar type of the state, normal and matrix entries.
/// @param state Admissible state at which to evaluate the derivatives.
/// @param normal Fixed unit normal pointing from left to right.
/// @param primitive Precomputed `dW/dU` from `flow::primitive_from_conservative_jacobian()` at `state`.
/// Rows `1..3` are assumed nonzero only in columns `0` and `row` (exact for any EOS in standard conservative variables).
/// @return 5x5 Jacobian matrix of flux densities with respect to conservative densities.
/// @details Rows are the mass, three momentum and energy fluxes per unit area. Columns are the corresponding densities.
template<class R>
KOKKOS_INLINE_FUNCTION math::Matrix5<R> physical_flux_jacobian(State<R> state, Vector<R> normal,
                                                               const math::Matrix5<R>& primitive) {
    const R un = state.velocity.dot(normal);
    const R mass_flux = state.density * un;
    const R energy_plus_pressure = conservative(state).total_energy_density + state.pressure;
    math::Matrix5<R> jacobian;

    // Each column varies one conserved density. The mass flux is momentum dotted with the fixed normal.
    for (std::size_t column = 0; column < 5; ++column) {
        const R dmass = column > 0 && column < 4 ? normal[column - 1] : R{0};
        const R dp = primitive(0, column);
        R dun = 0;
        if (column == 0) {
            dun = normal.x * primitive(1, 0) + normal.y * primitive(2, 0) + normal.z * primitive(3, 0);
            jacobian(1, 0) = mass_flux * primitive(1, 0) + normal.x * dp;
            jacobian(2, 0) = mass_flux * primitive(2, 0) + normal.y * dp;
            jacobian(3, 0) = mass_flux * primitive(3, 0) + normal.z * dp;
        } else {
            const R du_col = column < 4 ? primitive(column, column) : R{0};
            if (column < 4) dun = normal[column - 1] * du_col;
            jacobian(1, column) = state.velocity.x * dmass + normal.x * dp;
            jacobian(2, column) = state.velocity.y * dmass + normal.y * dp;
            jacobian(3, column) = state.velocity.z * dmass + normal.z * dp;
            if (column < 4) jacobian(column, column) += mass_flux * du_col;
        }
        jacobian(0, column) = dmass;

        // Differentiate the energy flux (rho*E + p) * un.
        const R denergy = column == 4 ? R{1} : R{0};
        jacobian(4, column) = un * (denergy + dp) + energy_plus_pressure * dun;
    }
    return jacobian;
}

/// @brief Differentiates physical_flux() at one state with respect to the five conservative densities.
/// @tparam R Scalar type of the state, normal and matrix entries.
/// @tparam EOS Equation of state with rhoe_derivatives(density, specific_internal_energy).
/// @param state Admissible state at which to evaluate the derivatives.
/// @param normal Fixed unit normal pointing from left to right.
/// @param eos Supplies the pressure derivatives through the state conversion.
/// @return 5x5 Jacobian matrix of flux densities with respect to conservative densities.
/// @details Rows are the mass, three momentum and energy fluxes per unit area. Columns are the corresponding densities.
template<class R, class EOS>
KOKKOS_INLINE_FUNCTION math::Matrix5<R> physical_flux_jacobian(State<R> state, Vector<R> normal, const EOS& eos) {
    const flow::InternalEnergyState<R> local{state.density, state.velocity, state.internal_energy};
    return physical_flux_jacobian(state, normal, flow::primitive_from_conservative_jacobian(local, eos));
}

} // namespace krona::numerics::riemann
