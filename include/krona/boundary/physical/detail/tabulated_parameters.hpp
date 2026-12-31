#pragma once

#include <krona/boundary/detail/config_binding.hpp>
#include <krona/boundary/detail/tabulated_values.hpp>
#include <krona/boundary/physical/configuration.hpp>
#include <krona/boundary/physical/detail/parameters.hpp>
#include <krona/boundary/physical/profiles.hpp>

#include <utility>

namespace krona::boundary::physical::detail {

/// @brief Shared constant or sampled patch storage used for one scalar parameter.
/// @tparam Real Type of the stored values.
/// @tparam Space Kokkos memory space holding the samples.
template<class Real, class Space>
using TabulatedScalar = boundary::detail::TabulatedPatchValues<Real, Space>;

/// @brief Groups three independently configured scalar providers into a vector.
/// @tparam Real Floating-point type of the vector and stored samples.
/// @tparam Space Kokkos memory space holding any sampled components.
template<class Real, class Space>
struct TabulatedVector {
    TabulatedScalar<Real, Space> x, y, z; ///< Scalar providers for the x, y, and z components.

    /// @brief Reads the three Cartesian components of this face's vector.
    /// @param context Face used to index any sampled array.
    /// @return Vector<Real> assembled from x, y, and z.
    KOKKOS_INLINE_FUNCTION Vector<Real> operator()(const FaceContext<Real>& context) const {
        return {x(context), y(context), z(context)};
    }

    /// @brief Checks that all three providers are usable on the assigned patch.
    /// @tparam Exec Execution space that will read the values.
    /// @param range Local face range assigned to this parameter.
    template<class Exec>
    void validate(PatchRange range) const {
        x.template validate<Exec>(range);
        y.template validate<Exec>(range);
        z.template validate<Exec>(range);
    }
};

/// @brief Builds numeric backflow data using the parameters of the configured mode.
/// @tparam Real Floating-point type of the condition.
/// @tparam Space Kokkos memory space of any profile arrays.
template<class Real, class Space>
struct TabulatedBackflow {
    BackflowMode mode = BackflowMode::Reject;           ///< Selected reverse-flow treatment.
    TabulatedScalar<Real, Space> pressure, temperature; ///< Reservoir pressure/temperature or backflow temperature.
    TabulatedVector<Real, Space> direction;             ///< Inward backflow direction provider.
    bool allow_choking = false;                         ///< Permits sonic fallback for total-condition backflow.

    /// @brief Evaluates the parameters required by the selected mode.
    /// @param context Current face and evaluation time.
    /// @return Backflow<Real> populated for mode.
    KOKKOS_INLINE_FUNCTION Backflow<Real> operator()(const FaceContext<Real>& context) const {
        Backflow<Real> result;
        result.mode = mode;
        if (mode == BackflowMode::TotalConditions) {
            result.reservoir = {pressure(context), temperature(context), direction(context), allow_choking};
        } else if (mode == BackflowMode::DirectionTemperature) {
            result.direction = direction(context);
            result.temperature = temperature(context);
        }
        return result;
    }

    /// @brief Validates the individual providers once on the host.
    /// @tparam Exec Execution space that will read the providers.
    /// @param range Local patch to which the outlet is bound.
    template<class Exec>
    void validate(PatchRange range) const {
        pressure.template validate<Exec>(range);
        temperature.template validate<Exec>(range);
        direction.template validate<Exec>(range);
    }
};

template<class Real, class Space, template<class> class Condition>
using TabulatedStaticFlow = StaticFlowParameters<Real, Condition, TabulatedScalar<Real, Space>, TabulatedScalar<Real, Space>,
    TabulatedVector<Real, Space>, TabulatedScalar<Real, Space>, TabulatedVector<Real, Space>>;

/// @brief Resolves each configured parameter to a constant or a sampled local array.
/// @tparam Model Flow model used to check the allowed backflow mode.
/// @tparam Exec Kokkos execution space uploading the local samples.
/// @tparam Real Arithmetic and storage type of the sampled data.
template<class Model, class Exec, class Real>
class TabulatedParameters {
public:
    using Space = typename Exec::memory_space; ///< Memory used for the sampled values.

    /// @brief Opens a binder for one patch. File reads occur when bind() asks for a parameter.
    /// @param range Local face interval for sampling.
    /// @param host Host mesh supplying local face centroids.
    /// @param comm Mesh communicator used by the profile loader.
    /// @param exec Execution instance receiving the sampled data.
    TabulatedParameters(PatchRange range, const mesh::host::MeshPart& host,
                        mpi::CommView comm, const Exec& exec)
        : range_(range), host_(host), comm_(comm), exec_(exec) {}

    /// @brief Binds the slip wall velocity.
    /// @param wall Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const SlipWall<InputParameter>& wall) {
        return slip_wall<Real>(vector(wall.velocity));
    }

    /// @brief Binds the adiabatic wall velocity.
    /// @param wall Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const AdiabaticWall<InputParameter>& wall) {
        return adiabatic_wall<Real>(vector(wall.velocity));
    }

    /// @brief Binds the wall temperature and velocity.
    /// @param wall Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const IsothermalWall<InputParameter>& wall) {
        auto temperature = scalar(wall.temperature);
        return isothermal_wall<Real>(std::move(temperature), vector(wall.velocity));
    }

    /// @brief Binds the wall heat flux and velocity.
    /// @param wall Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const HeatFluxWall<InputParameter>& wall) {
        auto flux = scalar(wall.flux);
        return heat_flux_wall<Real>(std::move(flux), vector(wall.velocity));
    }

    /// @brief Binds the inlet velocity and temperature.
    /// @param inlet Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const VelocityInlet<InputParameter>& inlet) {
        auto velocity = vector(inlet.velocity);
        return velocity_inlet<Real>(std::move(velocity), scalar(inlet.temperature));
    }

    /// @brief Binds the reservoir pressure, temperature and direction.
    /// @param inlet Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const TotalConditionsInlet<InputParameter>& inlet) {
        auto pressure = scalar(inlet.total_pressure);
        auto temperature = scalar(inlet.total_temperature);
        auto direction = vector(inlet.direction);
        return total_conditions_inlet<Real>(std::move(pressure), std::move(temperature),
                                           std::move(direction), inlet.allow_choking);
    }

    /// @brief Binds the supersonic inlet state.
    /// @param inlet Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const SupersonicInlet<InputParameter>& inlet) {
        return bind_static_flow(inlet);
    }

    /// @brief Binds the far-field state.
    /// @param ambient Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const FarField<InputParameter>& ambient) {
        return bind_static_flow(ambient);
    }

    /// @brief Binds the outlet pressure and backflow data.
    /// @param outlet Parsed condition.
    /// @return A condition with local face values.
    [[nodiscard]] auto bind(const PressureOutlet<InputParameter>& outlet) {
        auto pressure = scalar(outlet.pressure);
        return pressure_outlet<Real>(std::move(pressure), backflow(outlet.backflow));
    }

private:
    /// @brief Binds a state prescribed by velocity or by Mach number and direction.
    /// @tparam Condition Supersonic inlet or far field.
    /// @param condition Prescribed state.
    /// @return A provider for the complete state.
    template<template<class> class Condition>
    [[nodiscard]] auto bind_static_flow(const Condition<InputParameter>& condition) {
        const auto* mach = std::get_if<std::double_t>(&condition.mach);
        const bool use_mach = !mach || *mach != 0;
        return profiled<Condition<Real>>(TabulatedStaticFlow<Real, Space, Condition>{
            scalar(condition.pressure), scalar(condition.temperature), vector(condition.velocity),
            scalar(condition.mach, use_mach), vector(condition.direction)});
    }

    /// @brief Loads one component and checks prescribed Mach numbers after conversion.
    /// @param input Constant or CSV path.
    /// @param positive Require positive values for a prescribed Mach number.
    /// @return An inline constant or local face samples.
    [[nodiscard]] TabulatedScalar<Real, Space> scalar(const InputParameter& input, bool positive = false) {
        return boundary::detail::bind_parameter<Real>(input, range_, host_, comm_, exec_, [positive](Real value) {
            mpi::require(!positive || value > Real{0}, "Physical boundary: prescribed Mach number must be positive");
        });
    }

    /// @brief Binds components in the same order on every rank.
    /// @param input Cartesian components.
    /// @return A provider for the vector.
    [[nodiscard]] TabulatedVector<Real, Space> vector(const ConditionVector<InputParameter>& input) {
        return {scalar(input[0]), scalar(input[1]), scalar(input[2])};
    }

    /// @brief Loads only the parameters used when the outlet flow reverses.
    /// @param data Backflow mode and input parameters.
    /// @return A provider for the selected mode.
    [[nodiscard]] auto backflow(const Backflow<InputParameter>& data) {
        if (const char* issue = incompatible_backflow<Model>(data.mode))
            mpi::fatal(issue);
        TabulatedBackflow<Real, Space> result;
        result.mode = data.mode;
        if (data.mode == BackflowMode::TotalConditions) {
            result.pressure = scalar(data.reservoir.total_pressure);
            result.temperature = scalar(data.reservoir.total_temperature);
            result.direction = vector(data.reservoir.direction);
            result.allow_choking = data.reservoir.allow_choking;
        } else if (data.mode == BackflowMode::DirectionTemperature) {
            result.direction = vector(data.direction);
            result.temperature = scalar(data.temperature);
        }
        return profiled<Backflow<Real>>(result);
    }

    PatchRange range_;                     ///< Local face interval used to sample profiles.
    const mesh::host::MeshPart& host_;     ///< Host mesh supplying local face centroids.
    mpi::CommView comm_;                   ///< Communicator used for collective CSV reads.
    const Exec& exec_;                     ///< Execution instance receiving uploaded arrays.
};

} // namespace krona::boundary::physical::detail