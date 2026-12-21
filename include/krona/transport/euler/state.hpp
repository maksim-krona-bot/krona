#pragma once
#include <krona/flow/primitive.hpp>
#include <krona/numerics/riemann/eos.hpp>
#include <Kokkos_Array.hpp>

namespace krona::transport::euler {

namespace detail {

/// @brief Reports whether a primitive state has finite positive `p, T` and finite velocity.
/// @tparam R Scalar type of the primitive state.
/// @param q Primitive state `(p, u, v, w, T)`.
/// @return True if `q` can be passed to an EOS domain guard.
template<class R>
KOKKOS_INLINE_FUNCTION bool primitive_valid(flow::Primitive<R,true> q) {
    return Kokkos::isfinite(q.pressure)&&q.pressure>R{0}&&Kokkos::isfinite(q.temperature)&&q.temperature>R{0}&&
        Kokkos::isfinite(q.velocity.x)&&Kokkos::isfinite(q.velocity.y)&&Kokkos::isfinite(q.velocity.z);
}

/// @brief Reports whether a Riemann state and its conservative densities are finite and positive where required.
/// @tparam R Scalar type of the state.
/// @param q Riemann state produced by a state law.
/// @return True if density, pressure, sound speed are positive and all values are finite.
template<class R>
KOKKOS_INLINE_FUNCTION bool state_valid(numerics::riemann::State<R> q) {
    const auto u=numerics::riemann::conservative(q);
    return Kokkos::isfinite(q.density)&&q.density>R{0}&&Kokkos::isfinite(q.pressure)&&q.pressure>R{0}&&
        Kokkos::isfinite(q.internal_energy)&&Kokkos::isfinite(q.sound_speed)&&q.sound_speed>R{0}&&
        Kokkos::isfinite(u.density)&&Kokkos::isfinite(u.momentum.x)&&Kokkos::isfinite(u.momentum.y)&&
        Kokkos::isfinite(u.momentum.z)&&Kokkos::isfinite(u.total_energy_density);
}

/// @brief Validates primitive inputs before calling the state law (avoids expensive EOS calls on bad data).
/// @tparam R Scalar type of the primitive and resulting state.
/// @tparam StateLaw Callable converting `flow::Primitive<R, true>` to `numerics::riemann::State<R>`.
/// @param law State preparation policy.
/// @param primitive Input primitive state `(p, u, v, w, T)`.
/// @return Prepared Riemann state, or an invalid default state if `primitive` fails basic checks.
template<class R, class StateLaw>
KOKKOS_INLINE_FUNCTION numerics::riemann::State<R> prepare_state(const StateLaw& law,
                                                                 flow::Primitive<R, true> primitive) {
    if (!primitive_valid(primitive)) return {};
    return law(primitive);
}

/// @brief Packs a 5-element array `(p, u, v, w, T)` into `flow::Primitive`.
/// @tparam R Scalar type of the entries.
/// @param a Array ordered as `{p, u, v, w, T}`.
/// @return `flow::Primitive<R, true>` with the same components.
template<class R>
KOKKOS_INLINE_FUNCTION auto primitive(const Kokkos::Array<R,5>& a)
{ return flow::Primitive<R,true>{a[0],{a[1],a[2],a[3]},a[4]}; }

} // namespace detail

/// @brief Default domain guard for an EOS that accepts any finite positive pressure and temperature.
/// @details Basic positivity/finiteness is checked before invoking this guard.
struct PositivePT {
    /// @brief Accepts every primitive state that passed basic checks.
    /// @tparam EOS Equation-of-state type.
    /// @tparam Primitive Primitive state type.
    /// @return Always `true`.
    template<class EOS,class Primitive>
    KOKKOS_INLINE_FUNCTION bool operator()(const EOS&,const Primitive&) const { return true; }
};

/// @brief Prepares a Riemann state from pressure, velocity and temperature.
/// @tparam EOS Equation of state used to recover density, specific internal energy and sound speed.
/// @tparam Domain Callable deciding whether a primitive state lies inside the EOS domain.
template<class EOS,class Domain=PositivePT>
struct Thermodynamics {
    EOS eos;         ///< Equation of state copied into the kernel.
    Domain domain{}; ///< Optional extra check before calling the EOS.
    /// @brief Checks EOS and domain configuration on the host.
    void validate() const {
        eos.validate();
        if constexpr(requires{domain.validate();})domain.validate();
    }
    /// @brief Converts one primitive state, returning an invalid default state when the guard fails.
    /// @tparam R Scalar type of the input and resulting state.
    /// @param q Pressure, Cartesian velocity and absolute temperature.
    /// @return Prepared Riemann state, or a default invalid state if checks fail.
    template<class R>
    KOKKOS_INLINE_FUNCTION numerics::riemann::State<R> operator()(flow::Primitive<R,true> q) const {
        if(!detail::primitive_valid(q) || !domain(eos,q)) return {};
        return numerics::riemann::from_pT(eos, q.pressure, q.temperature, q.velocity);
    }
};

template<class EOS> Thermodynamics(EOS)->Thermodynamics<EOS>;
template<class EOS,class D> Thermodynamics(EOS,D)->Thermodynamics<EOS,D>;
} // namespace krona::transport::euler
