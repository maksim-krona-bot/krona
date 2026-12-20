#pragma once

#include <krona/boundary/physical/conditions.hpp>
#include <krona/boundary/physical/diagnostic_group.hpp>
#include <krona/diagnostics/abort_errors.hpp>
#include <krona/flow/primitive.hpp>
#include <krona/thermodynamics/ideal_gas.hpp>

namespace krona::boundary::physical {

/// @brief Model option for conditions that can run without a characteristic inlet or outlet policy.
struct NoCharacteristics {};

/// @brief Boundary policy for a calorically perfect gas using local one-dimensional normal compatibility.
struct PerfectGasCharacteristics {
    /// @brief Accepts an ideal-gas EOS whose parameters are checked by the model.
    /// @tparam Real Floating-point type of the EOS parameters.
    template<class Real>
    void validate(const thermodynamics::IdealGas<Real>&) const {}

    /// @brief Combines normal characteristics from the interior and ambient ideal-gas states.
    /// @tparam GasReal Floating-point type of the EOS parameters.
    /// @tparam Real Floating-point type of the face calculation.
    /// @tparam Errors Error handler for invalid states or incompatible characteristics.
    /// @param eos Ideal-gas equation of state.
    /// @param context Face context with the outward normal.
    /// @param inside Adjacent interior primitive state.
    /// @param specified Ambient static state with either Cartesian velocity or Mach and direction.
    /// @param errors Receives any failure during characteristic recovery.
    /// @return Recovered far-field primitive state, or inside on failure.
    template<class GasReal, class Real, class Errors>
    KOKKOS_INLINE_FUNCTION flow::Primitive<Real, true> far_field(const thermodynamics::IdealGas<GasReal>& eos,
                                                                 const FaceContext<Real>& context,
                                                                 flow::Primitive<Real, true> inside,
                                                                 FarField<Real> specified,
                                                                 const Errors& errors) const {
        thermodynamics::AcousticState<Real> interior, ambient;
        if (!eos.try_acoustic_from_pT(inside.pressure, inside.temperature, interior) ||
            !eos.try_acoustic_from_pT(specified.pressure, specified.temperature, ambient)) {
            errors.fail(Error::Characteristics, "Physical boundary: invalid far-field thermodynamic state");
            return inside;
        }

        const auto n = normal(context);
        const Real a_i = interior.sound_speed;
        const Real u_i = inside.velocity.dot(n);
        if (u_i >= a_i)
            return inside;

        const Real a_inf = ambient.sound_speed;
        const auto velocity = specified.mach > Real{0} ? specified.direction * (specified.mach * a_inf)
                                                       : specified.velocity;
        const flow::Primitive<Real, true> outside{specified.pressure, velocity, specified.temperature};
        if (u_i <= -a_i)
            return outside;

        const Real u_inf = velocity.dot(n);
        const Real gamma = static_cast<Real>(eos.gamma);
        const Real gamma_minus_one = gamma - Real{1};
        // Combine J+ from the interior with J- from the ambient flow.
        const Real u_face = u_i / Real{2} + u_inf / Real{2} + (a_i - a_inf) / gamma_minus_one;
        const Real a_face = a_i / Real{2} + a_inf / Real{2} + (gamma_minus_one / Real{4}) * (u_i - u_inf);
        if (!(a_face > Real{0}) || !Kokkos::isfinite(a_face) || !Kokkos::isfinite(u_face)) {
            errors.fail(Error::Characteristics, "Physical boundary: incompatible far-field characteristics");
            return inside;
        }

        // Entropy and tangential velocity follow the gas through the face.
        const bool inflow = u_face < Real{0};
        const auto& upstream = inflow ? outside : inside;
        const Real ratio = a_face / (inflow ? a_inf : a_i);
        const Real temperature_ratio = ratio * ratio;
        const Real pressure = upstream.pressure * Kokkos::pow(temperature_ratio, gamma / gamma_minus_one);
        const auto face_velocity = upstream.velocity + n * (u_face - upstream.velocity.dot(n));
        return {pressure, face_velocity, upstream.temperature * temperature_ratio};
    }

    /// @brief Uses the interior entropy and outgoing characteristic to recover a pressure-outlet state.
    /// @tparam EOS Ideal-gas equation of state.
    /// @tparam Real Floating-point type of the face calculation.
    /// @tparam Errors Error handler for an invalid characteristic state.
    /// @param eos Supplies the sound speed, temperature and entropy.
    /// @param c Face context with the outward normal.
    /// @param inside State adjacent to the boundary.
    /// @param pressure Target absolute pressure in the subsonic branch.
    /// @param errors Receives any characteristic error.
    /// @return Recovered outlet primitive state, or inside on failure.
    template<class EOS, class Real, class Errors=diagnostics::AbortErrors>
    KOKKOS_INLINE_FUNCTION flow::Primitive<Real,true> outlet(const EOS& eos,
                                                             const FaceContext<Real>& c, flow::Primitive<Real,true> inside,
                                                             Real pressure, const Errors& errors={}) const {
        const auto qi = eos.from_pT(inside.pressure,inside.temperature);
        const Real gm = static_cast<Real>(eos.gamma) - Real{1};
        const auto n = normal(c);
        const Real un = inside.velocity.dot(n);
        // Preserve the outgoing invariant and recover only the new normal velocity.
        const Real invariant = un + Real{2}*qi.sound_speed/gm;
        auto qb = eos.from_ps(pressure,qi.entropy);
        if (!(gm>Real{0}) || !(qi.sound_speed>Real{0}) || !(qb.sound_speed>Real{0}) ||
            !Kokkos::isfinite(invariant) || !Kokkos::isfinite(qb.sound_speed)) {
            errors.fail(Error::Characteristics,"Physical boundary: invalid characteristic thermodynamic state"); return inside;
        }
        Real ub = invariant - Real{2}*qb.sound_speed/gm;
        if (ub > qb.sound_speed) {
            // A subsonic interior cannot communicate an arbitrarily low back pressure.
            const Real sound = invariant*gm/(gm + Real{2});
            const Real T = sound*sound/(static_cast<Real>(eos.gamma)*static_cast<Real>(eos.gas_constant));
            const Real p = inside.pressure*Kokkos::pow(T/inside.temperature,
                static_cast<Real>(eos.gamma)/gm);
            qb = eos.from_pT(p,T);
            ub = qb.sound_speed;
        }
        return {qb.pressure, inside.velocity + n*(ub-un), qb.temperature};
    }

    /// @brief Finds a subsonic inflow consistent with a reservoir and the interior's outgoing characteristic.
    /// @tparam EOS Ideal-gas equation of state.
    /// @tparam Real Floating-point type of the face calculation.
    /// @tparam Errors Error handler for incompatible reservoir or flow data.
    /// @param eos Supplies thermodynamic properties of the interior and reservoir.
    /// @param c Face context with the outward normal.
    /// @param inside Adjacent state that supplies the outgoing characteristic.
    /// @param specified Stagnation conditions, inward unit direction and sonic fallback option.
    /// @param errors Receives any characteristic error.
    /// @return Recovered inlet primitive state, or inside on failure.
    template<class EOS, class Real, class Errors=diagnostics::AbortErrors>
    KOKKOS_INLINE_FUNCTION flow::Primitive<Real,true> inlet(const EOS& eos,
                                                            const FaceContext<Real>& c, flow::Primitive<Real,true> inside,
                                                            TotalConditionsInlet<Real> specified, const Errors& errors={}) const {
        const auto n = normal(c);
        const Real mu = specified.direction.dot(n);
        if (!(mu < Real{0})) { errors.fail(Error::Characteristics,"Physical boundary: inlet direction must point into the domain"); return inside; }
        const auto qi = eos.from_pT(inside.pressure,inside.temperature);
        const Real un = inside.velocity.dot(n);
        if (!(un > -qi.sound_speed)) {
            errors.fail(Error::Characteristics,"Physical boundary: total conditions do not specify a supersonic inflow state"); return inside;
        }
        const auto stagnation = eos.from_pT(specified.total_pressure,specified.total_temperature);
        const Real gm = static_cast<Real>(eos.gamma) - Real{1};
        const Real invariant = un + Real{2}*qi.sound_speed/gm;
        const Real resting_invariant = Real{2}*stagnation.sound_speed/gm;
        if (resting_invariant < invariant) {
            errors.fail(Error::Characteristics,"Physical boundary: total inlet data admit no inward characteristic solution"); return inside;
        }
        // At the sonic endpoint, the inward normal speed equals the static sound speed.
        const Real sonic_speed = Kokkos::sqrt(stagnation.sound_speed*stagnation.sound_speed/(mu*mu+gm/Real{2}));
        const Real sonic_sound = -mu*sonic_speed;
        Real speed = 0;
        if (mu*sonic_speed+Real{2}*sonic_sound/gm > invariant) {
            if (!specified.allow_choking) {
                errors.fail(Error::Characteristics,"Physical boundary: total inlet choked; explicitly allow_choking or supply a supersonic state"); return inside;
            }
            speed = sonic_speed;
        } else {
            // Solve for the speed along the prescribed direction on the subsonic branch.
            const Real a = mu*mu + Real{2}/gm;
            const Real b = -Real{2}*invariant*mu;
            const Real d = (invariant-resting_invariant)*(invariant+resting_invariant);
            const Real discriminant = Kokkos::fmax(Real{0},b*b-Real{4}*a*d);
            const Real root = Kokkos::sqrt(discriminant);
            speed = b > Real{0} ? -Real{2}*d/(b+root) : (-b+root)/(Real{2}*a);
            speed = Kokkos::fmin(sonic_speed,Kokkos::fmax(Real{0},speed));
        }
        // Subtract kinetic energy from the reservoir enthalpy to recover the static state.
        const Real enthalpy=stagnation.enthalpy-speed*speed/Real{2};
        if (!(enthalpy>Real{0}) || !Kokkos::isfinite(enthalpy)) {
            errors.fail(Error::Characteristics,"Physical boundary: invalid inlet static enthalpy"); return inside;
        }
        const auto qb = eos.from_hs(enthalpy,stagnation.entropy);
        return {qb.pressure,specified.direction*speed,qb.temperature};
    }
};

} // namespace krona::boundary::physical