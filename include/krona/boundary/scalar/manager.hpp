#pragma once

#include <krona/boundary/patch_manager.hpp>
#include <krona/boundary/scalar/detail/condition_binding.hpp>
#include <krona/boundary/scalar/fill.hpp>
#include <krona/boundary/scalar/status.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/numerics/gradient/validation.hpp>
#include <krona/fields/fields_view.hpp>

namespace krona::boundary::scalar {

namespace detail {

/// @brief Patch storage with scalar formulas and user-supplied alternatives.
/// @tparam Exec Execution space.
/// @tparam Real Face arithmetic type.
/// @tparam Extra Additional concrete conditions.
template<class Exec, class Real, class... Extra>
using ManagerBase = PatchManager<BoundaryLayout<Exec, Real>,
    std::variant<std::monostate, FixedValue<Real>, NormalGradient<Real>, FixedFlux<Real>,
                 std::remove_cvref_t<Extra>...>, Binding>;

} // namespace detail

/// @brief Stores the patch conditions for one scalar and dispatches their concrete types to Kokkos.
/// @tparam Exec Kokkos execution space used for boundary work.
/// @tparam Real Floating-point type used for face geometry and relations. Field storage may use another type.
/// @tparam CustomConditions Additional condition types, including built-in formulas with custom providers.
/// @details Share a BoundaryLayout between managers on the same mesh. Each manager owns its
/// condition objects and receives the field or callback at dispatch. Assign conditions and call
/// finalize() before dispatch. Keep the layout, mesh and borrowed input/output buffers alive through use.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal, class... CustomConditions>
class Manager : public detail::ManagerBase<Exec, Real, CustomConditions...> {
    using Base = detail::ManagerBase<Exec, Real, CustomConditions...>;

public:
    using typename Base::layout_type;

    /// @brief Creates a manager with an empty condition slot for each labelled patch.
    /// @param layout Existing layout that must outlive the manager and its submitted work.
    explicit Manager(const layout_type& layout) : Base(layout) {}

    /// @brief Creates a manager and binds numeric conditions from one scalar's configuration.
    /// @param layout Existing layout that supplies the patch IDs and names.
    /// @param config Conditions to bind. Call finalize() before using them.
    Manager(const layout_type& layout, const Configuration& config) : Manager(layout)
    { configure(config); }

    // Guard against binding a temporary layout to the manager's borrowed pointer.
    Manager(const layout_type&&) = delete;
    Manager(const layout_type&&, const Configuration&) = delete;

    /// @brief Replaces all patch bindings using numeric parameters from one scalar's configuration.
    /// @param config One entry per labelled mesh patch, plus the unlabelled condition when supplied.
    /// @details Match both the ID and the name of each patch. Use configure_tabulated() for CSV
    /// profiles. Finalize after binding, with an explicit condition for any unlabelled faces.
    void configure(const Configuration& config) {
        configure(config, [](const ConditionConfig&, PatchRange, const auto&) {
            mpi::fatal("Scalar boundary: CSV profile requires configure_tabulated");
        });
    }

    /// @brief Binds the configuration and uses a host callback to turn each profile path into a condition.
    /// @tparam Resolver Callback accepting (spec, range, assign) or (spec, assign).
    /// @param config Conditions for all labelled patches and optionally the unlabelled group.
    /// @param resolver Called for profile paths, including empty local ranges. Call assign(condition)
    /// exactly once and use a condition type supported by the manager.
    template<class Resolver>
    void configure(const Configuration& config, Resolver&& resolver) {
        this->configure_patches(config, [&](const ConditionConfig& spec, PatchRange range, const auto& assign) {
            if (const auto* value = std::get_if<std::double_t>(&spec.parameter)) {
                const Real parameter = boundary::detail::checked_parameter<Real>(*value, "Scalar boundary");
                detail::bind_parameter<Real>(spec.kind, parameter, assign);
            } else {
                boundary::detail::resolve_once(resolver, spec, range, assign, "Scalar boundary: profile resolver");
            }
        });
    }

    /// @brief Queues writes to the boundary face slots of a scalar field.
    /// @tparam Field Writable single-component field view.
    /// @tparam Law Converts prescribed flux density to a normal derivative when a FixedFlux patch is bound.
    /// @tparam Correction Device-callable object returning the explicit tangential correction for each face.
    /// @tparam Status Assembly status that includes the scalar boundary diagnostic group.
    /// @param field Extended field with owned cells, MPI ghosts and boundary face slots in that order.
    /// @param status Open diagnostic batch on the layout's execution instance. Call check() to finish it.
    /// @param law The flux law used by flux conditions.
    /// @param correction Explicit correction, typically the owner gradient dotted with the tangential displacement.
    /// @param time Time supplied to the condition and its providers through the face context.
    template<class Field, class Law = NoFluxLaw, class Correction = numerics::gradient::NoCorrection, class Status>
    void apply_async(Field field, Status& status, Law law = {}, Correction correction = {}, Real time = 0) const {
        static_assert(Field::components == 1, "Use apply_component_async for a selected component");
        apply_component_async(field.component(0), status, law, correction, time);
    }

    /// @brief Fills only the boundary gradients using the scalar relation and current owner gradients.
    /// @tparam Field Single-component field view, which may be read-only.
    /// @tparam Gradient Writable three-component field view.
    /// @tparam Status Open batch with scalar boundary diagnostics.
    /// @tparam Law Converts prescribed flux density to an outward normal derivative.
    /// @param field Extended scalar. Only owner values are read.
    /// @param gradient Extended Cartesian derivatives. Cell and ghost entries are preserved.
    /// @param status Diagnostics checked by the caller after submission.
    /// @param law Conversion law required for prescribed fluxes.
    /// @param time Evaluation time for boundary profiles.
    template<class Field, class Gradient, class Status, class Law = NoFluxLaw>
    void apply_gradient_async(Field field, Gradient gradient, Status& status, Law law = {}, Real time = 0) const {
        static_assert(Field::components == 1);
        fill_gradient_async<false>(*this, field.component(0), gradient, status, law, time);
    }

    /// @brief Queues writes to the boundary slots of a selected scalar component.
    /// @tparam View Writable rank-one Kokkos view. Strided component subviews are supported.
    /// @tparam Law Converts prescribed flux density to a normal derivative when needed.
    /// @tparam Correction Device-callable object returning the explicit tangential correction for each face.
    /// @tparam Status Assembly status that includes the scalar boundary diagnostic group.
    /// @param field Component with at least required_field_size() entries. Cell values stay in place.
    /// @param status Open diagnostic batch on the layout's execution instance.
    /// @param law Flux-to-gradient conversion for prescribed fluxes.
    /// @param correction Explicit correction to the owner value at the face.
    /// @param time Time supplied to the condition and its providers through the face context.
    template<class View, class Law = NoFluxLaw, class Correction = numerics::gradient::NoCorrection, class Status>
    void apply_component_async(View field, Status& status, Law law = {}, Correction correction = {}, Real time = 0) const {
        fill_component_async(*this, field, status, law, correction, time);
    }

    /// @brief Queues a callback with the affine face value and normal derivative, useful for matrix assembly.
    /// @tparam Sink Device-callable object accepting (context, Relation<Real>).
    /// @tparam Law Converts prescribed flux density to a normal derivative when needed.
    /// @tparam Correction Device-callable object returning the explicit tangential correction for each face.
    /// @tparam Status Assembly status that includes the scalar boundary diagnostic group.
    /// @param sink Callback receiving the face context and the corrected relation coefficients.
    /// @param status Open diagnostic batch on the layout's execution instance.
    /// @param law Flux-to-gradient conversion for prescribed fluxes.
    /// @param correction Explicit correction to the owner value at the face.
    /// @param time Time supplied to the condition and its providers through the face context.
    template<class Sink, class Law = NoFluxLaw, class Correction = numerics::gradient::NoCorrection, class Status>
    void evaluate_async(Sink sink, Status& status, Law law = {}, Correction correction = {}, Real time = 0) const {
        validate_relation_inputs<Law>(correction);
        auto flags = status.template device_flags<DiagnosticGroup>(this->execution_space());
        this->for_each_face_async(detail::EvaluateBoundary<Real, Sink, Law, Correction, decltype(flags)>{sink, law, correction, flags}, time);
    }

private:
    /// @brief Checks the bound conditions, whether a flux law is available, and optional correction metadata.
    /// @tparam Law Type supplied for flux-to-gradient conversion.
    /// @tparam Correction Tangential correction with an optional host validation method.
    /// @param correction Correction whose storage is checked against the owned-cell count when supported.
    template<class Law, class Correction>
    void validate_relation_inputs(const Correction& correction) const {
        this->require_finalized();
        if constexpr (!FluxLaw<Law, Real>)
            mpi::require(!this->needs_flux_law(),
                "Scalar boundary: FIXED_FLUX requires a flux law with normal_gradient(context, flux)");
        numerics::gradient::validate_correction_data<Exec>(correction, this->owned_cells());
    }
};

} // namespace krona::boundary::scalar
