#pragma once

#include <krona/fields/component.hpp>
#include <krona/flow/primitive.hpp>
#include <krona/mpi/error.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::flow {

/// @brief Marks a primitive-field binding that contains just pressure and velocity.
struct NoTemperature {};

namespace detail {

/// @brief Checks whether one component can supply the required cells or boundary slots.
/// @tparam Exec Execution space that will use the component.
/// @tparam Writable True when a kernel will write this component.
/// @tparam V Rank-one floating-point Kokkos view.
/// @param v Component view, including its stride.
/// @param count Minimum number of entries the caller needs.
template<class Exec, bool Writable, class V>
void validate_component(V v, std::size_t count) {
    static_assert(Kokkos::is_view<V>::value && V::rank == 1);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename V::memory_space>::accessible);
    static_assert(std::is_floating_point_v<typename V::non_const_value_type>);
    if constexpr (Writable) static_assert(!std::is_const_v<typename V::value_type>);
    mpi::require(v.extent(0)>=count,"Flow: invalid or undersized primitive component");
    (void)fields::descriptor_from_view(v);
}

/// @brief Checks that a finite value fits the destination type before a storage conversion.
/// @tparam To Floating-point type stored by the field.
/// @tparam From Arithmetic type of the value being stored.
/// @param value Value produced before storage.
template<class To,class From>
KOKKOS_INLINE_FUNCTION bool representable(From value) {
    using R=std::common_type_t<To,From>;
    constexpr R limit = static_cast<R>(Kokkos::finite_max_v<To>);
    return Kokkos::isfinite(value) && (static_cast<R>(value) <= limit) && (static_cast<R>(value) >= -limit);
}

}

/// @brief Groups the views of one primitive field, with support for split or interleaved storage.
/// @tparam P Pressure component view.
/// @tparam U X velocity component view.
/// @tparam V Y velocity component view.
/// @tparam W Z velocity component view.
/// @tparam T Temperature component view or NoTemperature for mechanical fields.
template<class P, class U, class V, class W, class T = NoTemperature>
struct PrimitiveViews {
    static constexpr bool thermal = !std::is_same_v<T, NoTemperature>; ///< Whether the field includes temperature.
    P pressure;    ///< Pressure values.
    U u;           ///< X velocity values.
    V v;           ///< Y velocity values.
    W w;           ///< Z velocity values.
    T temperature; ///< Temperature values when thermal is true.

    /// @brief Loads the primitive state at one index into the requested arithmetic type.
    /// @tparam Real Floating-point type used to read the primitive state.
    /// @param i Local cell or extended-field index.
    /// @return Primitive state read from index i and cast to Real.
    template<class Real>
    KOKKOS_INLINE_FUNCTION Primitive<Real, thermal> read(std::size_t i) const {
        Primitive<Real, thermal> s;
        s.pressure = static_cast<Real>(pressure(i));
        s.velocity = {static_cast<Real>(u(i)),static_cast<Real>(v(i)),static_cast<Real>(w(i))};
        if constexpr (thermal) s.temperature = static_cast<Real>(temperature(i));
        return s;
    }

    /// @brief Checks each value before writing, so a rejected state leaves all its components intact.
    /// @tparam Real Floating-point type of the computed state.
    /// @param s State to check against all destination component types.
    /// @return True if every component fits its destination type as a finite value.
    template<class Real>
    KOKKOS_INLINE_FUNCTION bool can_store(const Primitive<Real,thermal>& s) const {
        bool ok = detail::representable<typename P::non_const_value_type>(s.pressure) &&
            detail::representable<typename U::non_const_value_type>(s.velocity.x) &&
            detail::representable<typename V::non_const_value_type>(s.velocity.y) &&
            detail::representable<typename W::non_const_value_type>(s.velocity.z);
        if constexpr (thermal) ok = ok && detail::representable<typename T::non_const_value_type>(s.temperature);
        return ok;
    }

    /// @brief Writes one state after the caller checks can_store().
    /// @tparam Real Floating-point type of the computed state.
    /// @param i Extended-field index to write.
    /// @param s State to convert into the component storage types.
    template<class Real>
    KOKKOS_INLINE_FUNCTION void write(std::size_t i, const Primitive<Real, thermal>& s) const {
        pressure(i) = static_cast<typename P::non_const_value_type>(s.pressure);
        u(i) = static_cast<typename U::non_const_value_type>(s.velocity.x);
        v(i) = static_cast<typename V::non_const_value_type>(s.velocity.y);
        w(i) = static_cast<typename W::non_const_value_type>(s.velocity.z);
        if constexpr (thermal) temperature(i) = static_cast<typename T::non_const_value_type>(s.temperature);
    }

    /// @brief Validates every component view on the host.
    /// @tparam Exec Execution space that will use the views.
    /// @tparam Writable True for a binding that will receive face values.
    /// @param count Minimum extent required in each component.
    template<class Exec, bool Writable = false>
    void validate(std::size_t count) const {
        detail::validate_component<Exec,Writable>(pressure,count);
        detail::validate_component<Exec,Writable>(u,count);
        detail::validate_component<Exec,Writable>(v,count);
        detail::validate_component<Exec,Writable>(w,count);
        if constexpr (thermal) detail::validate_component<Exec,Writable>(temperature,count);
    }
};

/// @brief Binds rank-one views of pressure and the three Cartesian velocity components.
/// @tparam P Pressure view type.
/// @tparam U X velocity view type.
/// @tparam V Y velocity view type.
/// @tparam W Z velocity view type.
/// @param p Pressure values.
/// @param u X velocity values.
/// @param v Y velocity values.
/// @param w Z velocity values.
/// @return PrimitiveViews without temperature.
template<class P,class U,class V,class W>
auto primitive_components(P p, U u, V v, W w) { return PrimitiveViews<P,U,V,W>{p,u,v,w,{}}; }

/// @brief Binds rank-one views of pressure, Cartesian velocity and temperature.
/// @tparam P Pressure view type.
/// @tparam U X velocity view type.
/// @tparam V Y velocity view type.
/// @tparam W Z velocity view type.
/// @tparam T Temperature view type.
/// @param p Pressure values.
/// @param u X velocity values.
/// @param v Y velocity values.
/// @param w Z velocity values.
/// @param t Temperature values.
/// @return Thermal PrimitiveViews.
template<class P,class U,class V,class W,class T>
auto primitive_components(P p, U u, V v, W w, T t) { return PrimitiveViews<P,U,V,W,T>{p,u,v,w,t}; }

/// @brief Extracts the components from a scalar pressure field and a three-component velocity field.
/// @tparam P Scalar pressure field view type.
/// @tparam Velocity Three-component velocity field view type.
/// @param p Pressure field.
/// @param velocity Velocity field in x, y and z order.
/// @return PrimitiveViews without temperature.
template<class P,class Velocity>
auto primitive_views(P p,Velocity velocity) {
    static_assert(P::components == 1 && Velocity::components == 3);
    return primitive_components(p.component(0), velocity.component(0), velocity.component(1), velocity.component(2));
}
/// @brief Extracts the components of the pressure, velocity and temperature fields.
/// @tparam P Scalar pressure field view type.
/// @tparam Velocity Three-component velocity field view type.
/// @tparam T Scalar temperature field view type.
/// @param p Pressure field.
/// @param velocity Velocity field in x, y and z order.
/// @param temperature Temperature field.
/// @return Thermal PrimitiveViews.
template<class P,class Velocity,class T>
auto primitive_views(P p,Velocity velocity,T temperature) {
    static_assert(P::components == 1 && Velocity::components == 3 && T::components == 1);
    return primitive_components(p.component(0), velocity.component(0), velocity.component(1), velocity.component(2), temperature.component(0));
}

} // namespace krona::flow
