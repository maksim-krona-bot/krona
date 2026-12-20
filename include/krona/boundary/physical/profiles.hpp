#pragma once

#include <krona/boundary/physical/conditions.hpp>
#include <krona/boundary/profiles.hpp>

#include <type_traits>

namespace krona::boundary::physical {

/// @brief Stores a provider that produces a complete numeric condition at the current face and time.
/// @tparam Condition Numeric condition returned by the provider.
/// @tparam Provider Device-callable object accepting the face context.
template<class Condition, class Provider>
struct Profiled {
    using condition_type = Condition;
    Provider parameters; ///< Returns the complete Condition when called with the face context.

    /// @brief Asks the provider to check any patch metadata it borrows.
    /// @tparam Exec Execution space that will run the provider.
    /// @param range Local face range where the condition will be used.
    template<class Exec>
    void validate(PatchRange range) const { profile::validate<Exec>(parameters, range); }
};

/// @brief Exposes the numeric condition type for both direct and profiled conditions.
/// @tparam C Concrete type stored on the patch.
template<class C> struct ConditionType { using type = C; static constexpr bool profiled = false; };
template<class C, class P> struct ConditionType<Profiled<C, P>> { using type = C; static constexpr bool profiled = true; };
template<class C> using condition_type_t = typename ConditionType<std::remove_cvref_t<C>>::type;
template<class C> inline constexpr bool is_profiled = ConditionType<std::remove_cvref_t<C>>::profiled;

/// @brief Binds a custom provider that supplies a complete numeric condition for a face.
/// @tparam Condition Exact numeric type returned by the provider.
/// @tparam Provider Device-callable object supplying the condition.
/// @param provider Provider to store in the wrapper.
/// @return Profiled<Condition, Provider> wrapping provider.
template<class Condition, class Provider>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto profiled(Provider provider)
{ return Profiled<Condition, Provider>{provider}; }

/// @brief Returns the condition itself or samples the provider to build its numeric form.
/// @tparam C Direct condition or Profiled wrapper.
/// @tparam Context Face context accepted by the provider.
/// @param condition Condition assigned to the patch.
/// @param context Face and time to evaluate.
/// @return Numeric condition snapshot for this face and time.
template<class C, class Context>
KOKKOS_INLINE_FUNCTION auto sample_condition(const C& condition, const Context& context) {
    if constexpr (is_profiled<C>) {
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(condition.parameters(context))>, condition_type_t<C>>,
                      "Physical profile: provider must return its declared condition type");
        return condition.parameters(context);
    } else return condition;
}

/// @brief Reads the wall velocity for the inviscid mirror. Factory profiles sample just the velocity.
/// @tparam C Direct wall condition or a profiled wall.
/// @tparam Context Face context accepted by the velocity provider.
/// @param condition Wall condition assigned to the patch.
/// @param context Face and time to evaluate.
/// @return Sampled Cartesian wall velocity.
template<class C,class Context>
KOKKOS_INLINE_FUNCTION auto sample_wall_velocity(const C& condition,const Context& context) {
    if constexpr (is_profiled<C> && requires { condition.parameters.wall_velocity(context); })
        return condition.parameters.wall_velocity(context);
    else return sample_condition(condition,context).velocity;
}

/// @brief Marks a condition that requires an explicit heat-flux law before a manager launch.
/// @tparam C Direct condition type or Profiled wrapper.
template<class C> inline constexpr bool requires_flux_law=false;
template<class R> inline constexpr bool requires_flux_law<HeatFluxWall<R>> =true;
template<class C,class P> inline constexpr bool requires_flux_law<Profiled<C,P>> =requires_flux_law<C>;

namespace detail {
// Each provider can be a plain constant, a function of the current face and
// time, or a per-face array. Adapt the sampled value to the numeric condition.

/// @brief Samples a scalar provider and casts the result to R.
/// @tparam R Target floating-point type.
/// @tparam P Scalar constant or device-callable provider.
/// @tparam C Face context type.
/// @param p Provider to sample.
/// @param c Face context passed to p.
/// @return Sampled scalar value cast to R.
template<class R, class P, class C>
KOKKOS_INLINE_FUNCTION R scalar_parameter(const P& p, const C& c)
{ return static_cast<R>(profile::sample(p, c)); }

/// @brief Samples a Cartesian vector provider and casts its components to R.
/// @tparam R Target floating-point type.
/// @tparam P Vector constant or device-callable provider.
/// @tparam C Face context type.
/// @param p Provider to sample.
/// @param c Face context passed to p.
/// @return Sampled Vector<R>.
template<class R, class P, class C>
KOKKOS_INLINE_FUNCTION Vector<R> vector_parameter(const P& p, const C& c)
{ return math::cast<R>(profile::sample(p, c)); }

/// @brief Samples a wall condition whose only parameter is its velocity.
/// @tparam R Arithmetic type of the wall condition.
/// @tparam Wall Numeric wall type, templated on its arithmetic type.
/// @tparam V Provider of Cartesian wall velocity.
template<class R, template<class> class Wall, class V>
struct MechanicalParameters {
    V velocity; ///< Constant or provider returning the Cartesian wall velocity.

    /// @brief Samples only the wall velocity for inviscid mirror evaluation.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Sampled wall velocity as Vector<R>.
    template<class C> KOKKOS_INLINE_FUNCTION auto wall_velocity(const C& c) const { return vector_parameter<R>(velocity,c); }

    /// @brief Samples the wall velocity and constructs the numeric wall condition.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric Wall<R> with sampled velocity.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { return Wall<R>{vector_parameter<R>(velocity, c)}; }

    /// @brief Validates velocity provider metadata on the host.
    /// @tparam Exec Execution space that will read the provider.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const { profile::validate<Exec>(velocity, range); }
};

/// @brief Samples wall velocity and a thermal parameter while exposing a velocity-only path for Euler.
/// @tparam R Arithmetic type of the wall condition.
/// @tparam Wall Numeric wall type, templated on its arithmetic type.
/// @tparam P Provider of wall temperature or outward heat-flux density.
/// @tparam V Provider of Cartesian wall velocity.
template<class R, template<class> class Wall, class P, class V>
struct ThermalWallParameters {
    P parameter; ///< Constant or provider returning wall temperature or heat-flux density.
    V velocity;  ///< Constant or provider returning the Cartesian wall velocity.

    /// @brief Samples only the wall velocity so inviscid mirrors skip the thermal provider.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Sampled wall velocity as Vector<R>.
    template<class C> KOKKOS_INLINE_FUNCTION auto wall_velocity(const C& c) const { return vector_parameter<R>(velocity,c); }

    /// @brief Samples the thermal parameter and velocity to build the numeric wall condition.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric Wall<R> with sampled thermal parameter and velocity.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { return Wall<R>{scalar_parameter<R>(parameter,c),vector_parameter<R>(velocity,c)}; }

    /// @brief Validates thermal and velocity provider metadata on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const
    { profile::validate<Exec>(parameter,range); profile::validate<Exec>(velocity,range); }
};

/// @brief Samples the velocity and optional temperature of an incompressible inlet.
/// @tparam R Arithmetic type of the inlet condition.
/// @tparam V Provider of Cartesian inlet velocity.
/// @tparam T Provider of inlet temperature (used by thermal models).
template<class R, class V, class T>
struct VelocityParameters {
    V velocity;    ///< Constant or provider returning the Cartesian inlet velocity.
    T temperature; ///< Constant or provider returning the inlet temperature for thermal models.

    /// @brief Samples velocity and temperature to build VelocityInlet<R>.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric VelocityInlet<R>.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { return VelocityInlet<R>{vector_parameter<R>(velocity,c),scalar_parameter<R>(temperature,c)}; }

    /// @brief Validates velocity and temperature provider metadata on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const
    { profile::validate<Exec>(velocity,range); profile::validate<Exec>(temperature,range); }
};

/// @brief Samples stagnation conditions and flow direction for a total-conditions inlet.
/// @tparam R Arithmetic type of the inlet condition.
/// @tparam P Provider of stagnation (total) pressure.
/// @tparam T Provider of stagnation (total) temperature.
/// @tparam D Provider of inward flow direction.
template<class R, class P, class T, class D>
struct TotalParameters {
    P pressure;         ///< Constant or provider returning stagnation pressure.
    T temperature;      ///< Constant or provider returning stagnation temperature.
    D direction;        ///< Constant or provider returning the inward flow direction.
    bool allow_choking; ///< Allows sonic fallback when no subsonic inlet solution exists.

    /// @brief Samples reservoir parameters to build TotalConditionsInlet<R>.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric TotalConditionsInlet<R>.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { return TotalConditionsInlet<R>{scalar_parameter<R>(pressure,c),scalar_parameter<R>(temperature,c),
                                     vector_parameter<R>(direction,c),allow_choking}; }

    /// @brief Validates pressure, temperature and direction provider metadata on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const
    { profile::validate<Exec>(pressure,range); profile::validate<Exec>(temperature,range); profile::validate<Exec>(direction,range); }
};

/// @brief Samples static pressure, temperature and velocity given directly or via Mach and direction.
/// @tparam R Arithmetic type of the condition.
/// @tparam Condition Numeric condition template (SupersonicInlet or FarField).
/// @tparam P Provider of static pressure.
/// @tparam T Provider of static temperature.
/// @tparam V Provider of Cartesian velocity (used when mach is zero).
/// @tparam M Provider of Mach number.
/// @tparam D Provider of flow direction (used when mach is positive).
template<class R, template<class> class Condition, class P, class T, class V, class M, class D>
struct StaticFlowParameters {
    P pressure;    ///< Constant or provider returning static pressure.
    T temperature; ///< Constant or provider returning static temperature.
    V velocity;    ///< Constant or provider returning Cartesian velocity when mach is zero.
    M mach;        ///< Constant or provider returning Mach number (zero selects velocity).
    D direction;   ///< Constant or provider returning flow direction when mach is positive.

    /// @brief Samples all static-flow parameters to build Condition<R>.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric Condition<R>.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { return Condition<R>{scalar_parameter<R>(pressure,c),scalar_parameter<R>(temperature,c),
        vector_parameter<R>(velocity,c),scalar_parameter<R>(mach,c),vector_parameter<R>(direction,c)}; }

    /// @brief Validates all five provider objects on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const
    {
        profile::validate<Exec>(pressure,range); profile::validate<Exec>(temperature,range);
        profile::validate<Exec>(velocity,range); profile::validate<Exec>(mach,range); profile::validate<Exec>(direction,range);
    }
};

/// @brief Samples the outlet static pressure and its optional backflow specification.
/// @tparam R Arithmetic type of the outlet condition.
/// @tparam P Provider of target static pressure.
/// @tparam B Numeric Backflow<R> or a Profiled backflow provider.
template<class R, class P, class B>
struct OutletParameters {
    P pressure; ///< Constant or provider returning the target static outlet pressure.
    B backflow; ///< Numeric or profiled backflow data used when flow enters the outlet.

    /// @brief Samples pressure and backflow data to build PressureOutlet<R>.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric PressureOutlet<R>.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { return PressureOutlet<R>{scalar_parameter<R>(pressure,c),sample_condition(backflow,c)}; }

    /// @brief Validates pressure and backflow provider metadata on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const
    { profile::validate<Exec>(pressure,range); profile::validate<Exec>(backflow,range); }
};

/// @brief Samples a compressible reservoir and wraps it as total-condition backflow.
/// @tparam R Arithmetic type of the backflow condition.
/// @tparam Reservoir Numeric TotalConditionsInlet<R> or its Profiled wrapper.
template<class R, class Reservoir>
struct ReservoirParameters {
    Reservoir reservoir; ///< Numeric or profiled reservoir conditions for compressible reverse flow.

    /// @brief Samples the reservoir and builds Backflow<R> in TotalConditions mode.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric Backflow<R> with mode set to BackflowMode::TotalConditions.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const
    { Backflow<R> result; result.mode=BackflowMode::TotalConditions; result.reservoir=sample_condition(reservoir,c); return result; }

    /// @brief Validates reservoir provider metadata on the host.
    /// @tparam Exec Execution space that will read the provider.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const { profile::validate<Exec>(reservoir,range); }
};

/// @brief Samples the direction and temperature of incompressible backflow.
/// @tparam R Arithmetic type of the backflow condition.
/// @tparam D Provider of inward backflow direction.
/// @tparam T Provider of incoming fluid temperature (used by thermal models).
template<class R, class D, class T>
struct ReverseParameters {
    D direction;   ///< Constant or provider returning the inward backflow direction.
    T temperature; ///< Constant or provider returning the incoming temperature for thermal models.

    /// @brief Samples direction and temperature to build Backflow<R> in DirectionTemperature mode.
    /// @tparam C Face context type.
    /// @param c Face and time at which to sample.
    /// @return Numeric Backflow<R> with mode set to BackflowMode::DirectionTemperature.
    template<class C> KOKKOS_INLINE_FUNCTION auto operator()(const C& c) const {
        Backflow<R> result; result.mode=BackflowMode::DirectionTemperature;
        result.direction=vector_parameter<R>(direction,c); result.temperature=scalar_parameter<R>(temperature,c); return result;
    }

    /// @brief Validates direction and temperature provider metadata on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local face range receiving this condition.
    template<class Exec> void validate(PatchRange range) const
    { profile::validate<Exec>(direction,range); profile::validate<Exec>(temperature,range); }
};
} // namespace detail

/// @brief Builds a slip wall with a constant or profiled wall velocity.
/// @param velocity Supplies the Cartesian wall velocity.
template<class R=ComputeReal, class V>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto slip_wall(V velocity)
{ return profiled<SlipWall<R>>(detail::MechanicalParameters<R,SlipWall,V>{velocity}); }

/// @brief Builds an adiabatic no-slip wall, stationary by default.
/// @param velocity Supplies the Cartesian wall velocity.
template<class R=ComputeReal, class V=Vector<R>>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto adiabatic_wall(V velocity={})
{ return profiled<AdiabaticWall<R>>(detail::MechanicalParameters<R,AdiabaticWall,V>{velocity}); }

/// @brief Builds an isothermal no-slip wall with independently specified profiles.
/// @param temperature Supplies the positive wall temperature.
/// @param velocity Supplies the Cartesian wall velocity.
template<class R=ComputeReal, class T, class V=Vector<R>>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto isothermal_wall(T temperature, V velocity={})
{ return profiled<IsothermalWall<R>>(detail::ThermalWallParameters<R,IsothermalWall,T,V>{temperature,velocity}); }

/// @brief Builds a no-slip wall with a prescribed outward heat flux.
/// @param flux Supplies heat flux per unit area.
/// @param velocity Supplies the Cartesian wall velocity.
template<class R=ComputeReal, class F, class V=Vector<R>>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto heat_flux_wall(F flux, V velocity={})
{ return profiled<HeatFluxWall<R>>(detail::ThermalWallParameters<R,HeatFluxWall,F,V>{flux,velocity}); }

/// @brief Builds an incompressible inlet with specified velocity and optional temperature.
/// @param velocity Supplies the Cartesian inlet velocity.
/// @param temperature Supplies the temperature for a thermal model.
template<class R=ComputeReal, class V, class T=R>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto velocity_inlet(V velocity, T temperature={})
{ return profiled<VelocityInlet<R>>(detail::VelocityParameters<R,V,T>{velocity,temperature}); }

/// @brief Builds a characteristic inlet from individually supplied reservoir parameters.
/// @param pressure Supplies the stagnation pressure.
/// @param temperature Supplies the stagnation temperature.
/// @param direction Supplies the inward direction.
/// @param allow_choking Allows the characteristic policy to choose a sonic boundary state.
template<class R=ComputeReal, class P, class T, class D>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto total_conditions_inlet(P pressure,T temperature,D direction,bool allow_choking=false)
{ return profiled<TotalConditionsInlet<R>>(detail::TotalParameters<R,P,T,D>{pressure,temperature,direction,allow_choking}); }

/// @brief Builds a supersonic inlet with explicit Cartesian velocity.
/// @param pressure Supplies static pressure.
/// @param temperature Supplies static temperature.
/// @param velocity Supplies the full inlet velocity.
template<class R=ComputeReal, class P, class T, class V>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto supersonic_inlet(P pressure,T temperature,V velocity)
{ return profiled<SupersonicInlet<R>>(detail::StaticFlowParameters<R,SupersonicInlet,P,T,V,R,Vector<R>>{pressure,temperature,velocity,R{0},{}}); }

/// @brief Builds a supersonic inlet whose speed is set by Mach number and sound speed.
/// @param pressure Supplies static pressure.
/// @param temperature Supplies static temperature.
/// @param mach Supplies the prescribed Mach number.
/// @param direction Supplies the inward direction.
template<class R=ComputeReal, class P, class T, class M, class D>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto supersonic_mach_inlet(P pressure,T temperature,M mach,D direction)
{ return profiled<SupersonicInlet<R>>(detail::StaticFlowParameters<R,SupersonicInlet,P,T,Vector<R>,M,D>{pressure,temperature,{},mach,direction}); }

/// @brief Builds a far-field condition from ambient static pressure, temperature and Cartesian velocity.
/// @param pressure Supplies ambient absolute static pressure.
/// @param temperature Supplies ambient absolute static temperature.
/// @param velocity Supplies ambient Cartesian velocity.
/// @return Profiled FarField<R> condition.
template<class R=ComputeReal, class P, class T, class V>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto far_field(P pressure, T temperature, V velocity) {
    return profiled<FarField<R>>(
        detail::StaticFlowParameters<R, FarField, P, T, V, R, Vector<R>>{pressure, temperature, velocity, R{0}, {}});
}

/// @brief Builds a far-field condition with ambient velocity set by Mach number and direction.
/// @param pressure Supplies ambient absolute static pressure.
/// @param temperature Supplies ambient absolute static temperature.
/// @param mach Supplies positive ambient Mach number.
/// @param direction Supplies ambient flow direction.
/// @return Profiled FarField<R> condition.
template<class R=ComputeReal, class P, class T, class M, class D>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto far_field_mach(P pressure, T temperature, M mach, D direction) {
    return profiled<FarField<R>>(
        detail::StaticFlowParameters<R, FarField, P, T, Vector<R>, M, D>{pressure, temperature, {}, mach, direction});
}

/// @brief Builds an outlet with a prescribed pressure and an optional reverse-flow policy.
/// @param pressure Supplies the target static pressure.
/// @param backflow Numeric or profiled data for flow entering the domain.
template<class R=ComputeReal, class P, class B=Backflow<R>>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto pressure_outlet(P pressure,B backflow={})
{ return profiled<PressureOutlet<R>>(detail::OutletParameters<R,P,B>{pressure,backflow}); }

/// @brief Selects compressible total-condition backflow for use with pressure_outlet().
/// @param reservoir Numeric or profiled total-condition inlet.
template<class R=ComputeReal, class Reservoir>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto total_backflow(Reservoir reservoir)
{ return profiled<Backflow<R>>(detail::ReservoirParameters<R,Reservoir>{reservoir}); }

/// @brief Selects incompressible backflow with prescribed direction and optional temperature.
/// @param direction Supplies the inward direction.
/// @param temperature Supplies temperature for a thermal model.
template<class R=ComputeReal, class D, class T=R>
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto directional_backflow(D direction,T temperature={})
{ return profiled<Backflow<R>>(detail::ReverseParameters<R,D,T>{direction,temperature}); }

} // namespace krona::boundary::physical