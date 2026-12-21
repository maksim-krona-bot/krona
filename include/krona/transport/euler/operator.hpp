#pragma once
#include <krona/numerics/reconstruction/limiter_types.hpp>
#include <krona/numerics/riemann/hllc.hpp>
#include <krona/transport/detail/component_pack.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/euler/detail/kernels/boundary_jacobian.hpp>
#include <krona/transport/euler/detail/kernels/inner_jacobian.hpp>
#include <krona/transport/euler/detail/kernels/residual.hpp>
#include <krona/transport/euler/plan.hpp>
#include <krona/transport/face_range.hpp>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace krona::transport::euler {

/// @brief Adds inviscid fluxes to the residual and optionally assembles their Jacobian.
/// Residual entries are minus the outward face flux integrated over each owned cell's faces.
/// The Jacobian has the opposite sign and acts on conservative increments.
/// @tparam StateLaw Converts a primitive state (p, u, v, w, T) to a state the Riemann solver accepts.
/// @tparam Solver Computes flux per unit area from two states and a unit normal.
/// @tparam Exec Kokkos execution space used by the plan and the assembly status.
/// @tparam Real Scalar used for thermodynamics, reconstruction and face fluxes.
/// @tparam Accumulator Scalar used to multiply by face area and sum contributions.
template<class StateLaw, class Solver = numerics::riemann::Hllc<>, class Exec = execution::ExecutionSpace,
         class Real = ComputeReal, class Accumulator = AccumulationReal>
class EulerOperator {
    static_assert(std::is_floating_point_v<Real> && std::is_floating_point_v<Accumulator>);
    using Space = typename Exec::memory_space;                                ///< Memory space of borrowed mesh views.
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;                  ///< Writable flags for Euler kernels.
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>; ///< Owned-cell iteration policy.
    using FacePolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>; ///< Boundary-face iteration policy.
public:
    using execution_space = Exec;            ///< Execution space used for submissions.
    using memory_space = Space;              ///< Memory space accessible to the operator.
    using plan_type = EulerPlan<Exec, Real>; ///< Validated stencil and patch plan type.

    /// @brief Stores the mesh plan, state preparation policy and flux solver.
    /// @param plan Validated mesh, incident face lists and patch ranges.
    /// @param law State preparation policy used by the residual and Jacobian.
    /// @param solver Numerical flux used by the residual and default boundary Jacobian.
    EulerOperator(plan_type plan, StateLaw law, Solver solver = {})
        : plan_(std::move(plan)), law_(std::move(law)), solver_(std::move(solver)) {
        if constexpr (requires { law_.validate(); }) law_.validate();
    }

    /// @brief Adds contributions from the selected inner faces without waiting.
    /// @tparam Reconstruction Bound face profiles for pressure, velocity and temperature.
    /// @tparam Output Writable pack ordered as mass, three momentum components and energy.
    /// @tparam Rule CentroidIntegration or a prepared face rule with size, point_count and point access.
    /// @tparam Status Assembly status that includes the Euler diagnostic group.
    /// @param reconstruction Cell values and formulas with all inputs ready for the selected faces.
    /// @param output Residual to increment. Entries outside the selected owned rows are untouched.
    /// @param status Active assembly batch on this operator's execution instance.
    /// @param faces Half-open range of inner faces, including MPI interface faces if selected.
    /// @param cells Half-open range of owned rows.
    /// @param rule Samples in the local face order of the plan using its face normals.
    template<class Reconstruction, class Output, class Rule = CentroidIntegration, class Status>
    void add_inner_residual_async(Reconstruction reconstruction, Output output, Status& status,
                                  FaceRange faces = {}, numerics::reconstruction::CellRange cells = {},
                                  const Rule& rule = {}) const {
        validate_residual_rule(rule);
        validate_residual(reconstruction, output, false, false);
        submit_inner_residual(reconstruction, output, status.template device_flags<DiagnosticGroup>(execution_space_instance()),
                              inner_range(faces), cell_range(cells), rule);
    }

    /// @brief Adds exterior boundary contributions without waiting, one launch per nonempty patch.
    /// @tparam Reconstruction Bound face profiles supplying the interior trace.
    /// @tparam Output Writable residual pack in conservative component order.
    /// @tparam Boundary Physical boundary manager for the mesh held by the plan.
    /// @tparam Closure Policy that supplies the exterior trace to the Riemann solver.
    /// @tparam Rule CentroidIntegration or a prepared face rule with size, point_count and point access.
    /// @tparam Status Assembly status that includes the Euler diagnostic group.
    /// @param reconstruction Cell values and boundary reconstruction inputs.
    /// @param output Residual to increment.
    /// @param boundary Manager with the patch conditions and face geometry.
    /// @param status Active assembly batch on this operator's execution instance.
    /// @param closure Exterior trace policy; the default reads prepared boundary values for inlets and outlets.
    /// @param time Time at which to sample boundary profiles.
    /// @param cells Only boundary faces owned by a cell in this range contribute.
    /// @param rule Samples in the local face order of the plan using its face normals.
    /// @details Use EvaluatedExterior or a point-aware custom closure with prepared quadrature.
    template<class Reconstruction, class Output, class Boundary, class Closure = PreparedExterior,
             class Rule = CentroidIntegration, class Status>
    void add_boundary_residual_async(Reconstruction reconstruction, Output output, const Boundary& boundary,
                                     Status& status, Closure closure = {}, Real time = 0,
                                     numerics::reconstruction::CellRange cells = {}, const Rule& rule = {}) const {
        validate_residual_rule<Closure>(rule);
        validate_boundary_request<Closure>(boundary, time);
        validate_residual(reconstruction, output, true, detail::uses_prepared_face<Closure>);
        const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
        submit_boundary_residual(reconstruction, output, boundary, flags, closure, time, cell_range(cells), rule);
    }

    /// @brief Adds all inner-face and boundary contributions without waiting or clearing the residual.
    /// The caller makes halo data ready before this call.
    /// @tparam Reconstruction Bound face profiles for pressure, velocity and temperature.
    /// @tparam Output Writable residual pack in conservative component order.
    /// @tparam Boundary Physical boundary manager for the mesh held by the plan.
    /// @tparam Closure Policy that supplies the exterior trace to the Riemann solver.
    /// @tparam Rule CentroidIntegration or a prepared face quadrature rule.
    /// @tparam Status Assembly status that includes the Euler diagnostic group.
    /// @param reconstruction Cell values and reconstruction inputs for inner and boundary faces.
    /// @param output Residual to increment.
    /// @param boundary Manager with the patch conditions and face geometry.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param closure Policy used to obtain each exterior trace.
    /// @param time Time at which to sample boundary profiles.
    /// @param cells Half-open range of owned rows to update.
    /// @param rule Samples in the local face order of the plan.
    /// @copydetails add_boundary_residual_async
    template<class Reconstruction, class Output, class Boundary, class Closure = PreparedExterior,
             class Rule = CentroidIntegration, class Status>
    void add_residual_async(Reconstruction reconstruction, Output output, const Boundary& boundary,
                            Status& status, Closure closure = {}, Real time = 0,
                            numerics::reconstruction::CellRange cells = {}, const Rule& rule = {}) const {
        // Check the full request before either kernel can change the residual.
        validate_residual_rule<Closure>(rule);
        validate_boundary_request<Closure>(boundary, time);
        validate_residual(reconstruction, output, true, detail::uses_prepared_face<Closure>);
        cells = cell_range(cells);
        const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
        submit_inner_residual(reconstruction, output, flags, inner_range({}), cells, rule);
        submit_boundary_residual(reconstruction, output, boundary, flags, closure, time, cells, rule);
    }

    /// @brief Adds the compact inner-face Jacobian of outward flux to owned BSR rows.
    /// Linearizes once per face using the owner and neighbour cell-centre states.
    /// @tparam Target Writable BSR blocks and the face-to-entry map.
    /// @tparam Primitives Pack of pressure, velocity and temperature at cell centres.
    /// @tparam Linearization Policy that returns the owner and neighbour derivative blocks.
    /// @tparam Status Assembly status that includes the Euler diagnostic group.
    /// @param target Matrix entries to increment.
    /// @param values Primitive states including all halo values used by the selected faces.
    /// @param status Active assembly batch.
    /// @param linearization Derivative policy such as FrozenRusanov.
    /// @param faces Half-open inner-face range.
    /// @param cells Half-open owned-row range.
    template<class Target, class Primitives, class Linearization, class Status>
    void add_inner_jacobian_async(Target target, Primitives values, Status& status,
                                  Linearization linearization, FaceRange faces = {}, 
                                  numerics::reconstruction::CellRange cells = {}) const {
        validate_jacobian_target(target.blocks, target.entries);
        transport::detail::validate_pack<Exec, 5, false>(values, static_cast<std::size_t>(plan_.mesh_view().sizes.n_cells));
        const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
        submit_inner_jacobian(target, values, flags, linearization, inner_range(faces), cell_range(cells));
    }

    /// @brief Adds physical boundary blocks to owned diagonals using the selected closure.
    /// Linearizes once per face using the interior trace and boundary closure at the face centroid.
    /// Use the same reconstruction, closure and time as for the boundary residual.
    /// @tparam Target Writable BSR blocks and their entry map.
    /// @tparam Reconstruction Bound face profiles of pressure, velocity and temperature.
    /// @tparam Boundary Physical boundary manager for the mesh held by the plan.
    /// @tparam Closure Exterior trace policy used in the residual.
    /// @tparam Linearization Policy that returns a boundary flux derivative for one face.
    /// @tparam Status Assembly status that includes the Euler diagnostic group.
    /// @param target Matrix whose owner diagonal blocks are incremented.
    /// @param reconstruction Primitive fields and interior trace formulas.
    /// @param boundary Manager supplying the conditions and face geometry.
    /// @param status Active assembly batch.
    /// @param closure Policy used to obtain each exterior trace.
    /// @param time Time at which to sample boundary profiles.
    /// @param cells Only boundary faces owned by a cell in this range contribute.
    /// @param linearization Boundary derivative policy. The default uses finite differences.
    template<class Target, class Reconstruction, class Boundary, class Closure,
             class Linearization = FiniteDifferenceBoundary, class Status>
    void add_boundary_jacobian_async(Target target, Reconstruction reconstruction, const Boundary& boundary,
                                     Status& status, Closure closure,
                                     Real time = 0, numerics::reconstruction::CellRange cells = {},
                                     Linearization linearization = {}) const {
        validate_jacobian_target(target.blocks, target.entries);
        validate_boundary_request<Closure>(boundary, time);
        validate_reconstruction(reconstruction, true, detail::jacobian_uses_prepared_face<Closure, Linearization>);
        const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
        submit_boundary_jacobian(target, reconstruction, boundary, flags, closure, time, cell_range(cells), linearization);
    }

    /// @brief Adds both inner and exterior boundary blocks to the matrix without clearing it.
    /// @tparam Target Writable BSR blocks and their entry map.
    /// @tparam Reconstruction Bound face profiles of pressure, velocity and temperature.
    /// @tparam Boundary Physical boundary manager for the mesh held by the plan.
    /// @tparam InnerLinearization Policy that differentiates inner-face fluxes.
    /// @tparam Closure Exterior trace policy used in the residual.
    /// @tparam BoundaryLinearization Policy that differentiates the exterior boundary flux.
    /// @tparam Status Assembly status that includes the Euler diagnostic group.
    /// @param target Matrix entries to increment.
    /// @param reconstruction Primitive fields and interior trace formulas.
    /// @param boundary Manager supplying the conditions and face geometry.
    /// @param status Active assembly batch.
    /// @param inner Inner-face derivative policy such as FrozenRusanov.
    /// @param closure Policy used to obtain each exterior trace.
    /// @param time Time at which to sample boundary profiles.
    /// @param cells Half-open owned-row range.
    /// @param outer Boundary derivative policy. The default uses finite differences.
    template<class Target, class Reconstruction, class Boundary, class InnerLinearization, class Closure,
             class BoundaryLinearization = FiniteDifferenceBoundary, class Status>
    void add_jacobian_async(Target target, Reconstruction reconstruction, const Boundary& boundary,
                            Status& status, InnerLinearization inner, Closure closure, Real time = 0,
                            numerics::reconstruction::CellRange cells = {}, BoundaryLinearization outer = {}) const {
        validate_jacobian_target(target.blocks, target.entries);
        validate_boundary_request<Closure>(boundary, time);
        validate_reconstruction(reconstruction, true,
                                detail::jacobian_uses_prepared_face<Closure, BoundaryLinearization>);
        cells = cell_range(cells);
        const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
        submit_inner_jacobian(target, reconstruction.values(), flags, inner, inner_range({}), cells);
        submit_boundary_jacobian(target, reconstruction, boundary, flags, closure, time, cells, outer);
    }

    /// @brief Returns the mesh plan used by all assembly paths.
    /// @return Const reference to the stored Euler plan.
    [[nodiscard]] const plan_type& plan() const noexcept { return plan_; }
    /// @brief Returns the instance on which contributions are queued.
    /// @return Const reference to the plan's execution instance.
    [[nodiscard]] const Exec& execution_space_instance() const noexcept { return plan_.execution_space_instance(); }
private:
    plan_type plan_; ///< Validated mesh stencil, patch ranges, and execution instance.
    StateLaw law_;   ///< Primitive-to-Riemann-state conversion policy.
    Solver solver_;  ///< Riemann solver returning unit-area fluxes.

    /// @brief Resolves and checks a half-open inner-face range (`end == -1` selects through `n_inner_faces`).
    /// @param range Requested inner-face interval.
    /// @return Validated half-open face interval.
    FaceRange inner_range(FaceRange range) const {
        const auto count = plan_.mesh_view().sizes.n_inner_faces;
        if (range.end == -1) range.end = count;
        mpi::require(range.begin >= 0 && range.end >= range.begin && range.end <= count, "Euler: invalid inner face range");
        return range;
    }

    /// @brief Checks BSR block width (5x5), memory accessibility, and entry-map extents.
    /// @tparam Blocks Writable rank-3 block view.
    /// @tparam Entries Face/row-to-entry index map.
    /// @param blocks Matrix block storage.
    /// @param entries Index map matching the local mesh.
    template<class Blocks, class Entries>
    void validate_jacobian_target(const Blocks& blocks, const Entries& entries) const {
        using Value = typename Blocks::value_type;
        static_assert(Blocks::rank == 3);
        static_assert(std::is_floating_point_v<Value> && !std::is_const_v<Value>);
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Blocks::memory_space>::accessible
                      && Kokkos::SpaceAccessibility<Exec, typename Entries::memory_space>::accessible);
        const auto sizes = plan_.mesh_view().sizes;
        mpi::require(blocks.extent(1) == 5 && blocks.extent(2) == 5
                     && entries.diagonal.extent(0) == static_cast<std::size_t>(sizes.n_own)
                     && entries.owner_entries.extent(0) == static_cast<std::size_t>(sizes.n_inner_faces)
                     && entries.neighbour_entries.extent(0) == static_cast<std::size_t>(sizes.n_internal_faces),
                     "Euler: Jacobian target dimensions do not match the mesh");
    }

    /// @brief Checks that the boundary manager is compressible/thermal, `time` is finite, and geometry matches.
    /// @tparam Closure Exterior-state closure type (guarded against passing `time` in the closure slot).
    /// @tparam Boundary Physical boundary manager type.
    /// @param boundary Manager to check against the plan.
    /// @param time Evaluation time for boundary profiles.
    template<class Closure, class Boundary>
    void validate_boundary_request(const Boundary& boundary, Real time) const {
        using Model = typename Boundary::model_type;
        static_assert(Model::compressible && Model::thermal, "Euler requires a compressible thermal boundary model");
        static_assert(!std::is_arithmetic_v<Closure>, "Pass time after an explicit boundary closure policy");
        mpi::require(std::isfinite(time), "Euler: time must be finite");
        validate_boundary(boundary);
    }

    /// @brief Validates reconstruction inputs for the requested face sets and prepared-face requirement.
    /// @tparam Reconstruction Bound face-trace adapter type.
    /// @param reconstruction Reconstruction object to check.
    /// @param with_boundary Whether to also validate boundary trace inputs.
    /// @param needs_prepared Whether the primitive pack must include physical-face slots.
    template<class Reconstruction>
    void validate_reconstruction(const Reconstruction& reconstruction, bool with_boundary, bool needs_prepared) const {
        const auto sizes = plan_.mesh_view().sizes;
        const auto cells = static_cast<std::size_t>(sizes.n_cells);
        const auto boundary_slots = needs_prepared ? static_cast<std::size_t>(sizes.n_faces - sizes.n_inner_faces) : 0;
        reconstruction.template validate<Exec>(cells, cells + boundary_slots, with_boundary);
    }

    /// @brief Checks face quadrature compatibility with the closure and local face count.
    /// @tparam Closure Exterior-state closure type (quadrature rejects `PreparedExterior`).
    /// @tparam Rule `CentroidIntegration` or a prepared face quadrature rule.
    /// @param rule Rule instance to check.
    template<class Closure = void, class Rule>
    void validate_residual_rule(const Rule& rule) const {
        if constexpr (!std::is_same_v<Rule, CentroidIntegration>) {
            static_assert(!std::is_same_v<Closure, PreparedExterior>,
                          "Euler quadrature requires EvaluatedExterior or a point-aware custom closure");
            if constexpr (requires { typename Rule::memory_space; })
                static_assert(Kokkos::SpaceAccessibility<Exec, typename Rule::memory_space>::accessible,
                              "Euler quadrature must be accessible on the execution space");
            mpi::require(rule.size() == static_cast<std::size_t>(plan_.mesh_view().sizes.n_faces),
                         "Euler: quadrature face count does not match the mesh");
        }
    }

    /// @brief Launches the inner-face residual kernel (assumes host checks already passed).
    /// @tparam Reconstruction Bound face-trace adapter type.
    /// @tparam Output Writable conservative residual pack.
    /// @tparam Rule `CentroidIntegration` or prepared face quadrature rule.
    /// @param reconstruction Primitive fields and inner-face trace formulas.
    /// @param output Initialized owned residual pack to increment.
    /// @param flags Writable flags for Euler diagnostics.
    /// @param faces Validated half-open inner-face interval.
    /// @param cells Validated half-open owned-cell interval.
    /// @param rule Face integration rule.
    template<class Reconstruction, class Output, class Rule>
    void submit_inner_residual(Reconstruction reconstruction, Output output, Flags flags,
                               FaceRange faces, numerics::reconstruction::CellRange cells, 
                               const Rule& rule) const {
        if (faces.begin == faces.end || cells.begin == cells.end) return;
        const auto physics = detail::Physics<Real, Reconstruction, StateLaw, Solver, Flags>{
                                                            reconstruction, law_, solver_, flags};
        using Rows = detail::InnerResidualRows<Space, Real, Accumulator, Output, decltype(physics), Rule>;
        mpi::guarded([&] {
            Kokkos::parallel_for("euler/inner_rows", Policy(execution_space_instance(), cells.begin, cells.end),
                Rows{detail::stencil_data(plan_.mesh_view(), plan_.connectivity_view()), output, physics, faces, rule});
        });
    }

    /// @brief Launches one boundary residual kernel per nonempty patch (assumes host checks already passed).
    /// @tparam Reconstruction Bound face-trace adapter type.
    /// @tparam Output Writable conservative residual pack.
    /// @tparam Boundary Physical boundary manager type.
    /// @tparam Closure Exterior-state closure type.
    /// @tparam Rule `CentroidIntegration` or prepared face quadrature rule.
    /// @param reconstruction Primitive fields and boundary trace formulas.
    /// @param output Initialized owned residual pack to increment.
    /// @param boundary Manager providing patch ranges, conditions, and model.
    /// @param flags Writable flags for Euler diagnostics.
    /// @param closure Policy producing the exterior state.
    /// @param time Evaluation time for boundary profiles.
    /// @param cells Validated half-open owned-cell interval.
    /// @param rule Face integration rule.
    template<class Reconstruction, class Output, class Boundary, class Closure, class Rule>
    void submit_boundary_residual(Reconstruction reconstruction, Output output, const Boundary& boundary,
                                  Flags flags, Closure closure, Real time, numerics::reconstruction::CellRange cells,
                                  const Rule& rule) const {
        if (cells.begin == cells.end) return;
        const auto physics = detail::Physics<Real, Reconstruction, StateLaw, Solver, Flags>{
            reconstruction, law_, solver_, flags};
        const auto& exec = execution_space_instance();
        boundary.for_each_patch([&](auto range, const auto& condition) {
            if (range.begin == range.end) return;
            using Condition = std::remove_cvref_t<decltype(condition)>;
            using Faces = detail::BoundaryResidualFaces<Space, Real, Accumulator, Output, decltype(physics),
                typename Boundary::model_type, Condition, Closure, Rule>;
            Kokkos::parallel_for("euler/boundary_residual", FacePolicy(exec, range.begin, range.end),
                Faces{boundary.geometry_view(), output, physics, boundary.model(), condition, closure, cells, time, rule});
        });
    }

    /// @brief Launches the inner-face Jacobian on the selected owned rows.
    /// @tparam Target Writable BSR blocks and their entry map.
    /// @tparam Primitives Cell-centred primitive pack.
    /// @tparam Linearization Policy that computes the owner and neighbour derivative blocks.
    /// @param target Matrix entries to increment.
    /// @param values Cell states including the ghosts read by the selected faces.
    /// @param flags Writable flags for reporting Euler errors.
    /// @param linearization Inner-face derivative policy.
    /// @param faces Validated half-open inner-face range.
    /// @param cells Validated half-open owned-row range.
    template<class Target, class Primitives, class Linearization>
    void submit_inner_jacobian(Target target, Primitives values, Flags flags,
                               Linearization linearization, FaceRange faces, 
                               numerics::reconstruction::CellRange cells) const {
        const auto& exec = execution_space_instance();
        if (faces.begin == faces.end || cells.begin == cells.end) return;
        using Rows = detail::InnerJacobianRows<Space, Real, Accumulator, Target, Primitives, StateLaw, Linearization,
                                               Flags>;
        mpi::guarded([&] {
            Kokkos::parallel_for("euler/inner_jacobian", Policy(exec, cells.begin, cells.end),
                Rows{detail::stencil_data(plan_.mesh_view(), plan_.connectivity_view()),
                     target, values, law_, linearization, flags, faces});
        });
    }

    /// @brief Launches the boundary Jacobian for each nonempty patch.
    /// @tparam Target Writable BSR blocks and their entry map.
    /// @tparam Reconstruction Bound face profiles supplying the interior trace.
    /// @tparam Boundary Physical boundary manager for the mesh held by the plan.
    /// @tparam Closure Policy that supplies the exterior trace to the Riemann solver.
    /// @tparam Linearization Policy that computes the boundary flux derivative.
    /// @param target Matrix whose owner diagonal blocks are incremented.
    /// @param reconstruction Primitive fields and interior trace formulas.
    /// @param boundary Manager supplying the conditions and face geometry.
    /// @param flags Writable flags for reporting Euler errors.
    /// @param closure Policy used to obtain each exterior trace.
    /// @param time Time at which to sample boundary profiles.
    /// @param cells Validated half-open owned-row range.
    /// @param linearization Boundary flux derivative policy.
    template<class Target, class Reconstruction, class Boundary, class Closure, class Linearization>
    void submit_boundary_jacobian(Target target, Reconstruction reconstruction, const Boundary& boundary,
                                  Flags flags, Closure closure, Real time,
                                  numerics::reconstruction::CellRange cells, 
                                  Linearization linearization) const {
        const auto& exec = execution_space_instance();
        if (cells.begin == cells.end) return;
        const auto physics = detail::Physics<Real, Reconstruction, StateLaw, Solver, Flags>{
            reconstruction, law_, solver_, flags};
        boundary.for_each_patch([&](auto range, const auto& condition) {
            if (range.begin == range.end) return;
            using Condition = std::remove_cvref_t<decltype(condition)>;
            using Faces = detail::BoundaryJacobianFaces<Space, Real, Accumulator, Target, decltype(physics),
                typename Boundary::model_type, Condition, Closure, Linearization>;
            Kokkos::parallel_for("euler/boundary_jacobian", FacePolicy(exec, range.begin, range.end),
                Faces{boundary.geometry_view(), target, physics, boundary.model(),
                      condition, closure, linearization, cells, time});
        });
    }

    /// @brief Resolves and checks a half-open owned-cell range (`end == max` selects through `n_own`).
    /// @param range Requested owned-cell interval.
    /// @return Validated half-open owned-cell interval.
    numerics::reconstruction::CellRange cell_range(numerics::reconstruction::CellRange range) const {
        const auto count = static_cast<std::size_t>(plan_.mesh_view().sizes.n_own);
        if (range.end == std::numeric_limits<std::size_t>::max()) range.end = count;
        mpi::require(range.begin <= range.end && range.end <= count, "Euler: invalid owned cell range");
        return range;
    }

    /// @brief Checks input/output shapes and rejects exact pointer aliases with the residual pack.
    /// @tparam Reconstruction Bound face-trace adapter type.
    /// @tparam Output Writable conservative residual pack.
    /// @param reconstruction Reconstruction object whose inputs must not alias `output`.
    /// @param output Residual pack to validate.
    /// @param with_boundary Whether boundary trace inputs are included in the launch.
    /// @param needs_prepared Whether the primitive pack must cover physical-face slots.
    template<class Reconstruction, class Output>
    void validate_residual(const Reconstruction& reconstruction, const Output& output,
                           bool with_boundary, bool needs_prepared) const {
        const auto owned = static_cast<std::size_t>(plan_.mesh_view().sizes.n_own);
        validate_reconstruction(reconstruction, with_boundary, needs_prepared);
        transport::detail::validate_pack<Exec, 5, true>(output, owned);
        if (owned == 0) return;
        transport::detail::reject_exact_alias(reconstruction.values(), output);
        reconstruction.visit_inputs([&](const char*, const auto& input, std::size_t, auto...) {
            if constexpr (requires { input.x; input.y; input.z; }) {
                transport::detail::reject_exact_alias(input.x, output);
                transport::detail::reject_exact_alias(input.y, output);
                transport::detail::reject_exact_alias(input.z, output);
            } else {
                transport::detail::reject_exact_alias(input, output);
            }
        }, with_boundary);
    }
    /// @brief Verifies that the boundary manager shares device geometry and host patch ranges with the plan.
    /// @tparam Boundary Physical boundary manager type.
    /// @param boundary Manager to compare against `plan_`.
    template<class Boundary>
    void validate_boundary(const Boundary& boundary) const {
        transport::detail::validate_face_boundary(plan_, boundary);
    }
};
template<class Exec, class Real, class Law, class Solver>
EulerOperator(EulerPlan<Exec, Real>, Law, Solver) -> EulerOperator<Law, Solver, Exec, Real>;

template<class Exec, class Real, class Law>
EulerOperator(EulerPlan<Exec, Real>, Law) -> EulerOperator<Law, numerics::riemann::Hllc<>, Exec, Real>;

} // namespace krona::transport::euler
