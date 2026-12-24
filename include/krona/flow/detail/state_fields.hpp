#pragma once

#include <krona/flow/conservative.hpp>
#include <krona/flow/primitive_fields.hpp>

namespace krona::flow::detail {

/// @brief Binds the five thermal primitive components of a field pack.
/// @tparam Field Pack of pressure, velocity and temperature components.
/// @param field Field pack in p, u, v, w and T order.
/// @return Primitive views borrowing the component storage.
template<class Field>
auto primitive_views(Field field) {
    return primitive_components(field.template component<0>(), field.template component<1>(),
                                field.template component<2>(), field.template component<3>(),
                                field.template component<4>());
}

/// @brief Loads one cell's conservative components for local arithmetic.
/// @tparam Pack Input pack in density, momentum and energy density order.
/// @param pack Conservative fields.
/// @param cell Index into the pack.
/// @return Conservative state at the requested cell.
template<class Pack>
KOKKOS_INLINE_FUNCTION auto load_conserved(const Pack& pack, std::size_t cell) {
    using R = typename Pack::value_type;
    return Conservative<R>{pack.template get<0>(cell),
                          {pack.template get<1>(cell), 
                           pack.template get<2>(cell), 
                           pack.template get<3>(cell)},
                           pack.template get<4>(cell)};
}

/// @brief Stores one cell's conservative state.
/// @tparam Pack Writable pack in density, momentum and energy density order.
/// @tparam Real Arithmetic type of the conservative state.
/// @param pack Conservative fields.
/// @param cell Index into the pack.
/// @param state State to write.
template<class Pack, class Real>
KOKKOS_INLINE_FUNCTION void store_conserved(const Pack& pack, std::size_t cell,
                                            const Conservative<Real>& state) {
    pack.template get<0>(cell) = state.density;
    pack.template get<1>(cell) = state.momentum.x;
    pack.template get<2>(cell) = state.momentum.y;
    pack.template get<3>(cell) = state.momentum.z;
    pack.template get<4>(cell) = state.total_energy_density;
}

/// @brief Checks that the primitives fit their fields and p and T remain positive after conversion.
/// @tparam Storage Value type used for the pressure and temperature positivity check.
/// @tparam Views Writable thermal primitive field binding.
/// @tparam Real Arithmetic type of the primitive state.
/// @param views Primitive fields that would receive the state.
/// @param state State to check.
/// @return True if the state fits and both pressure and temperature remain positive.
template<class Storage, class Views, class Real>
KOKKOS_INLINE_FUNCTION bool storable_primitive(const Views& views, const Primitive<Real, true>& state) {
    return views.can_store(state) 
           && static_cast<Storage>(state.pressure) > Storage{0}
           && static_cast<Storage>(state.temperature) > Storage{0};
}

} // namespace krona::flow::detail
