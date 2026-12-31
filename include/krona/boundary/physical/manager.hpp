#pragma once

#include <krona/boundary/detail/config_binding.hpp>
#include <krona/boundary/fill_gradient.hpp>
#include <krona/boundary/patch_manager.hpp>
#include <krona/numerics/gradient/validation.hpp>
#include <krona/boundary/physical/configuration.hpp>
#include <krona/boundary/physical/detail/condition_cast.hpp>
#include <krona/boundary/physical/detail/kernels.hpp>
#include <krona/boundary/physical/detail/validation.hpp>
#include <krona/boundary/physical/status.hpp>

#include <utility>
#include <variant>

namespace krona::boundary::physical {

namespace detail {

/// @brief Owns the physical model and prepares conditions for that model.
/// @tparam Model Flow model used for closure and parameter validation.
template<class Model>
struct Binding : PatchPolicy {
    static constexpr const char* label = "boundary/physical/for_each_face"; ///< Kernel name.
    Model model; ///< Model copied into physical evaluation kernels.

    /// @brief Identifies heat-flux walls, including profiled walls.
    /// @tparam C Concrete physical condition.
    template<class C>
    static constexpr bool needs_law = requires_flux_law<C>;

    /// @brief Checks model compatibility and prepares constant parameters.
    /// @tparam C Registered physical condition.
    /// @param condition Unprepared condition from a direct assignment or configuration.
    /// @return Validated binding for the host slot.
    template<class C>
    C prepare(C condition) const { return detail::prepare(std::move(condition), model); }
};

/// @brief Patch storage shared with custom physical conditions.
/// @tparam Model Flow model.
/// @tparam Exec Execution space.
/// @tparam Real Primitive state precision.
/// @tparam Extra Additional concrete conditions.
template<class Model, class Exec, class Real, class... Extra>
using ManagerBase = PatchManager<BoundaryLayout<Exec, Real>,
    ConditionVariant<Real, std::monostate, std::remove_cvref_t<Extra>...>, Binding<Model>>;

} // namespace detail

/// @brief Assigns physical conditions to mesh patches and dispatches their concrete types to Kokkos.
/// @tparam Model Flow model, for example Compressible with an EOS and a characteristic policy.
/// @tparam Exec Kokkos execution space used for boundary kernels.
/// @tparam Real Floating-point type of the face context and boundary calculations.
/// @tparam CustomConditions Additional condition types, including built-in conditions with profiled parameters.
/// @details The manager owns the model and condition objects and borrows the layout and mesh arrays.
/// Fields and callbacks are supplied for each launch. Assign conditions and call finalize() before use.
template<class Model, class Exec = execution::ExecutionSpace, class Real = ComputeReal,
         class... CustomConditions>
class Manager : public detail::ManagerBase<Model, Exec, Real, CustomConditions...> {
    using Base = detail::ManagerBase<Model, Exec, Real, CustomConditions...>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

public:
    using typename Base::layout_type;
    /// @brief Flow model stored by the manager.
    using model_type = Model;
    /// @brief Primitive state with temperature when the flow model includes it.
    using state_type = flow::Primitive<Real, Model::thermal>;

    /// @brief Checks the model and creates an unassigned slot for every patch.
    /// @param layout Layout that must outlive the manager and its submissions.
    /// @param model Flow model to use for this boundary.
    Manager(const layout_type& layout, Model model) : Base(layout, detail::Binding<Model>{{}, std::move(model)}) {
        mpi::guarded([&] { this->model().validate(); });
    }

    /// @brief Creates a manager with numeric conditions from a configuration.
    /// @param layout Shared mesh layout used to match patch IDs and names.
    /// @param model Flow model to use for this boundary.
    /// @param config Conditions for the mesh patches. Call finalize() after binding.
    Manager(const layout_type& layout, Model model, const Configuration& config)
        : Manager(layout, std::move(model)) {
        configure(config);
    }
    Manager(const layout_type&&, Model) = delete;
    Manager(const layout_type&&, Model, const Configuration&) = delete;

    /// @brief Binds numeric conditions for all labelled patches and the optional unlabelled group.
    /// @param config Conditions to match to the layout by patch ID and name.
    void configure(const Configuration& config) {
        configure(config, [](const auto&, PatchRange, const auto&) {
            mpi::fatal("Physical boundary: CSV profile requires configure_tabulated");
        });
    }

    /// @brief Binds a configuration and delegates file-backed conditions to a host resolver.
    /// @tparam Resolver Callback that calls assign(typed_condition) exactly once for a profile.
    /// @param config Conditions to match to the layout by patch ID and name.
    /// @param resolver Receives the file-backed specification, local face range and assignment callback.
    template<class Resolver> void configure(const Configuration& config, Resolver&& resolver) {
        this->configure_patches(config, [&](const ConfigCondition& spec, PatchRange range, const auto& assign) {
            std::visit([&](const auto& c) {
                using Type = std::remove_cvref_t<decltype(c)>;
                if constexpr (std::is_same_v<Type, Symmetry> || std::is_same_v<Type, SupersonicOutlet>)
                    assign(c);
                else if (const auto numeric = detail::condition_cast<Real>(c))
                    assign(*numeric);
                else
                    boundary::detail::resolve_once(resolver, c, range, assign, "Physical boundary: profile resolver");
            }, spec);
        });
    }

    /// @brief Submits device kernels that evaluate physical face values.
    /// @details For each successful evaluation, the kernel passes the face context
    /// and the computed state to the supplied device callback.
    /// @tparam Sink Device-callable object accepting (context, state).
    /// @tparam Reader Device callable returning the interior state from (context, condition).
    /// @tparam Law Converts a prescribed heat-flux density to a normal temperature derivative.
    /// @tparam Correction Groups the tangential increments for pressure, velocity and temperature.
    /// @tparam Status Assembly status that includes the physical boundary diagnostic group.
    /// @param sink Runs for each face whose evaluation succeeds.
    /// @param reader Supplies the interior state, optionally reconstructed by a numerical operator.
    /// @param status Open diagnostic batch on the layout's execution instance.
    /// @param law Heat-flux conversion used by the condition.
    /// @param correction Explicit corrections used for the physical trace.
    /// @param time Time at which to evaluate the profiles.
    template<class Sink, class Reader, class Law = scalar::NoFluxLaw, class Correction = Corrections<>, class Status>
    void evaluate_face_async(Sink sink, Reader reader, Status& status, Law law = {},
                             Correction correction = {}, Real time = 0) const {
        validate_inputs<Law>(correction);
        validate_reader(reader);
        const auto flags = status.template device_flags<DiagnosticGroup>(this->execution_space());
        submit<false>(detail::CheckedSink<Sink>{sink}, reader, flags, law, correction, time);
    }

    /// @brief Submits device kernels that evaluate inviscid exterior states.
    /// @details For each successful evaluation, the kernel passes the face context
    /// and the computed exterior state to the supplied device callback.
    /// @tparam Sink Device-callable object accepting (context, state).
    /// @tparam Reader Device callable returning the interior trace from (context, condition).
    /// @tparam Law Optional explicit law for a custom inviscid condition.
    /// @tparam Correction Optional correction for an open or custom condition.
    /// @tparam Status Assembly status that includes the physical boundary diagnostic group.
    /// @param sink Receives the exterior state for each successful face.
    /// @param reader Supplies the interior trace to pair with the exterior state.
    /// @param status Open diagnostic batch on the layout's execution instance.
    /// @param law Law forwarded to custom exterior methods.
    /// @param correction Corrections used by open or custom conditions.
    /// @param time Time at which to sample the prescribed profiles.
    template<class Sink, class Reader, class Law = scalar::NoFluxLaw, class Correction = Corrections<>, class Status>
    void evaluate_exterior_async(Sink sink, Reader reader, Status& status, Law law = {},
                                 Correction correction = {}, Real time = 0) const {
        this->require_finalized();
        validate_corrections(correction);
        validate_reader(reader);
        const auto flags = status.template device_flags<DiagnosticGroup>(this->execution_space());
        submit<true>(detail::CheckedSink<Sink>{sink}, reader, flags, law, correction, time);
    }

    /// @brief Queues writes of the physical trace into the boundary slots of extended primitive fields.
    /// @tparam Fields Writable binding of primitive components with the same thermal capability as Model.
    /// @tparam Law Converts a prescribed heat-flux density to a normal temperature derivative.
    /// @tparam Correction Groups the tangential increments for pressure, velocity and temperature.
    /// @tparam Status Assembly status that includes the physical boundary diagnostic group.
    /// @param fields Supplies the owner state and receives the physical trace.
    /// @param status Open diagnostic batch on the layout's execution instance.
    /// @param law Heat-flux conversion used by the selected condition.
    /// @param correction Explicit corrections used for the physical trace.
    /// @param time Time at which to evaluate the profiles.
    template<class Fields, class Law = scalar::NoFluxLaw, class Correction = Corrections<>, class Status>
    void apply_async(Fields fields, Status& status, Law law = {}, Correction correction = {},
                     Real time = 0) const {
        static_assert(Fields::thermal == Model::thermal,
                      "Primitive binding must match the model's thermal capability");
        mpi::guarded([&] { fields.template validate<Exec, true>(this->required_field_size()); });
        validate_inputs<Law>(correction);
        const auto flags = status.template device_flags<DiagnosticGroup>(this->execution_space());
        submit<false>(detail::Fill<Fields>{fields}, OwnerReader{fields}, flags, law, correction, time);
    }

    /// @brief Fills only the boundary gradients from resolved physical face samples.
    /// @details Fill the face values with current tangential corrections before this call.
    /// @tparam Group Diagnostic group registered in the calling operator's batch.
    /// @tparam BadOutput Slot for invalid face gradients.
    /// @tparam Values Extended field or component pack in the caller's component order.
    /// @tparam Gradients Writable field or pack with one xyz triple per input component.
    /// @tparam Status Open diagnostic batch on the manager's execution instance.
    /// @param values Current cell and face values, read only.
    /// @param gradients Extended Cartesian derivatives. Cell and ghost entries are preserved.
    /// @param status Diagnostics checked by the caller after submission.
    template<class Group = DiagnosticGroup, auto BadOutput = Error::Output,
             class Values, class Gradients, class Status>
    void apply_gradient_async(const Values& values, const Gradients& gradients, Status& status) const {
        this->require_finalized();
        boundary::fill_gradients_async<Group, BadOutput>(*this, values, gradients, status);
    }

    /// @brief Returns the model used by direct kernel consumers such as the Euler operator.
    /// @return Read-only reference to the stored flow model.
    [[nodiscard]] const Model& model() const noexcept {
        return this->policy().model;
    }

private:
    /// @brief Ensures the manager is finalized, a flux law is supplied when needed, and corrections are valid.
    /// @tparam Law Flux-to-gradient law passed to the launch.
    /// @tparam C Corrections bundle passed to the launch.
    /// @param correction Corrections checked against the owned-cell count.
    template<class Law, class C> void validate_inputs(const C& correction) const {
        this->require_finalized();
        if constexpr (!scalar::FluxLaw<Law, Real>)
            mpi::require(!this->needs_flux_law(), "Physical boundary: heat-flux wall requires an explicit flux law");
        validate_corrections(correction);
    }

    /// @brief Runs optional host metadata validation on an interior-state reader.
    /// @tparam Reader Device-callable reader with an optional validate<Exec>(owned_count) method.
    /// @param reader Reader checked against the owned-cell count.
    template<class Reader> void validate_reader(const Reader& reader) const {
        const auto owned = this->owned_cells();
        if constexpr (requires { reader.template validate<Exec>(owned); })
            mpi::guarded([&] { reader.template validate<Exec>(owned); });
    }

    /// @brief Validates pressure, velocity and (for thermal models) temperature corrections.
    /// @tparam C Corrections bundle exposing pressure, velocity and optional temperature members.
    /// @param correction Corrections checked against the owned-cell count.
    template<class C> void validate_corrections(const C& correction) const {
        const auto count = this->owned_cells();
        numerics::gradient::validate_correction_data<Exec>(correction.pressure, count);
        numerics::gradient::validate_correction_data<Exec>(correction.velocity, count);
        if constexpr (Model::thermal)
            numerics::gradient::validate_correction_data<Exec>(correction.temperature, count);
    }

    /// @brief Launches one evaluator per boundary face after the inputs have been checked.
    /// @tparam Exterior True for exterior states, false for physical face values.
    /// @tparam Sink Device callable that consumes each successful result.
    /// @tparam Reader Device callable that supplies the interior state.
    /// @tparam Law Flux-to-gradient conversion used by thermal walls.
    /// @tparam Correction Explicit increments applied by the boundary condition.
    /// @param sink Receives successful face results.
    /// @param reader Supplies the interior state for the current face.
    /// @param flags Writable flags for reporting physical boundary errors.
    /// @param law Heat-flux conversion for the current submission.
    /// @param correction Explicit correction for the current submission.
    /// @param time Time at which to evaluate boundary profiles.
    template<bool Exterior, class Sink, class Reader, class Law, class Correction>
    void submit(Sink sink, Reader reader, Flags flags, Law law, Correction correction, Real time) const {
        this->for_each_face_async(
            detail::Evaluate<Exterior, Model, Reader, Sink, Law, Correction, Flags>{
                model(), reader, sink, law, correction, flags}, time);
    }
};

} // namespace krona::boundary::physical
