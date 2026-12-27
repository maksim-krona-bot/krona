#pragma once

#include <krona/transport/assembly/validation.hpp>

#include <krona/transport/viscous/plan.hpp>
#include <krona/transport/assembly/views.hpp>
#include <krona/transport/face_range.hpp>
#include <krona/transport/viscous/detail/kernels/boundary.hpp>
#include <krona/transport/viscous/detail/kernels/inner.hpp>
#include <krona/transport/viscous/detail/validation.hpp>

namespace krona::transport::viscous {

/// @brief Adds viscous momentum and energy fluxes or their compact block Jacobian.
/// @tparam Exec Kokkos execution space used by the plan, boundary manager and assembly status.
/// @tparam Real Scalar type used for face states, fluxes and their derivatives.
/// @tparam Properties Device-copyable policy whose evaluate<Real>(state) returns dynamic
/// viscosity and thermal conductivity at the given face state.
/// @tparam EOS Equation of state used by the inner Jacobian to recover density and internal
/// energy from p and T and to form derivatives of primitives with respect to conservative variables.
/// @tparam Accumulator Scalar type used to multiply fluxes and derivatives by face area
/// and sum contributions in each owned row.
/// @details The residual subtracts integrated outward viscous flux. The Jacobian differentiates
/// the positive outward flux sum and acts on conservative increments. Residual components
/// and block rows and columns follow mass, x/y/z momentum and total energy order.
///
/// The input packs use local cell IDs. Values are ordered p, u, v, w, T. Gradients use
/// 3 * primitive_index + axis_index with axes ordered x, y, z. Supply unlimited cell
/// gradients. The flux uses velocity and temperature derivatives.
///
/// Each add_*_async call queues additive work on the plan's execution instance.
/// The caller initializes targets and makes the fields and required MPI ghosts ready.
/// Keep all borrowed storage alive until the work completes, and keep inputs disjoint
/// from writable targets. Open a batch with AssemblyStatus::begin_async() and call
/// AssemblyStatus::check() after the last submission to wait for and check the batch.
template<class Exec, class Real, class Properties, class EOS, class Accumulator = AccumulationReal>
class ViscousOperator {
public:
    using Plan = OperatorPlan<Exec, Real>;      ///< Mesh plan type borrowed by the operator.
    using Space = typename Exec::memory_space;  ///< Memory space used by the stencil.

    /// @brief Borrows a mesh plan and stores copies of the material policy and equation of state.
    /// @param plan Validated mesh and cell-to-face lists with a host patch catalog.
    /// The plan must outlive the operator.
    /// @param properties Model used to evaluate viscosity and thermal conductivity on faces.
    /// @param eos Equation of state for the inner Jacobian. Use the same EOS in the boundary model.
    /// @param bulk Uniform, finite, nonnegative bulk viscosity in the isotropic stress term.
    ViscousOperator(const Plan& plan, Properties properties, EOS eos, Real bulk = 0)
                    : plan_(&plan), properties_(properties), eos_(eos), bulk_(bulk) {
        mpi::require(plan.has_patch_catalog(), "Viscous: operator plan requires a host patch catalog");
        mpi::require(std::isfinite(bulk_) && bulk_ >= Real{0}, "Viscous: bulk viscosity must be finite and nonnegative");
        mpi::guarded([&] {
            if constexpr (requires { properties_.validate(); }) properties_.validate();
            if constexpr (requires { eos_.validate(); }) eos_.validate();
        });
    }

    /// @brief Rejects temporary plans because the operator borrows the plan.
    ViscousOperator(Plan&&, Properties, EOS, Real = 0) = delete;

    /// @brief Queues the viscous residual contributions from the selected inner faces.
    /// @tparam Values Readable five-component pack of cell-centred primitive variables.
    /// @tparam Gradients Readable 15-component pack of Cartesian cell gradients.
    /// @tparam Output Writable five-component residual pack indexed by owned cell ID.
    /// @tparam Status Assembly status that includes the viscous diagnostic group.
    /// @param values Primitive values ready in owned cells. Also supply current MPI ghost
    /// values when the range reaches the interface faces.
    /// @param gradients Cell gradients with the same owned and ghost coverage as values.
    /// @param output Residual to increment by minus the integrated outward viscous flux.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param faces Half-open range of local inner face IDs. The default covers all inner
    /// faces, including MPI interfaces. Use end = -1 to extend the range to the end.
    template<class Values, class Gradients, class Output, class Status>
    void add_inner_residual_async(const Values& values, const Gradients& gradients, Output output,
                                  Status& status, FaceRange faces = {}) const {
        faces = validate_inner<false>(values, gradients, output, faces);
        const auto flags = status.template device_flags<DiagnosticGroup>(plan_->execution_space_instance());
        submit_inner<false>(values, gradients, output, flags, faces);
    }

    /// @brief Queues viscous residual contributions from the physical boundary faces.
    /// @tparam Values Readable five-component pack of cell-centred primitive variables.
    /// @tparam Gradients Readable 15-component pack of Cartesian cell gradients.
    /// @tparam Output Writable five-component residual pack indexed by owned cell ID.
    /// @tparam Boundary Finalized physical boundary manager with a compressible thermal model.
    /// @tparam Status Assembly status that includes the viscous diagnostic group.
    /// @param values Primitive values in owned cells.
    /// @param gradients Cell gradients in owned cells.
    /// @param output Residual to increment atomically at each boundary face's owner.
    /// @param boundary Manager supplying conditions and geometry from the same mesh and patch
    /// catalog, on the same execution instance as the plan.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param time Finite physical time at which to sample boundary profiles.
    template<class Values, class Gradients, class Output, class Boundary, class Status>
    void add_boundary_residual_async(const Values& values, const Gradients& gradients, Output output,
                                     const Boundary& boundary, Status& status, Real time = 0) const {
        validate<false>(values, gradients, output, plan_->mesh_view().sizes.n_own);
        detail::validate_boundary(*plan_, boundary, time);
        const auto flags = status.template device_flags<DiagnosticGroup>(plan_->execution_space_instance());
        submit_boundary<false>(values, gradients, output, boundary, flags, WallLinearization{}, time);
    }

    /// @brief Queues both inner-face and physical boundary residual contributions.
    /// @tparam Values Readable five-component pack of cell-centred primitive variables.
    /// @tparam Gradients Readable 15-component pack of Cartesian cell gradients.
    /// @tparam Output Writable five-component residual pack indexed by owned cell ID.
    /// @tparam Boundary Finalized physical boundary manager with a compressible thermal model.
    /// @tparam Status Assembly status that includes the viscous diagnostic group.
    /// @param values Primitive values in owned cells and current MPI ghosts.
    /// @param gradients Cell gradients in owned cells and current MPI ghosts.
    /// @param output Residual to increment by minus the integrated outward viscous flux.
    /// @param boundary Manager supplying boundary conditions and geometry on the plan's
    /// mesh, patch numbering and execution instance.
    /// @param status Open assembly batch shared by both submissions.
    /// @param time Finite physical time at which to sample boundary profiles.
    template<class Values, class Gradients, class Output, class Boundary, class Status>
    void add_residual_async(const Values& values, const Gradients& gradients, Output output,
                            const Boundary& boundary, Status& status, Real time = 0) const {
        add_inner_residual_async(values, gradients, output, status);
        add_boundary_residual_async(values, gradients, output, boundary, status, time);
    }

    /// @brief Queues compact inner-face Jacobian contributions to the owned matrix rows.
    /// The linearization keeps the face material coefficients and cell gradients fixed.
    /// @tparam Values Readable five-component pack of cell-centred primitive variables.
    /// @tparam Gradients Readable 15-component pack of Cartesian cell gradients.
    /// @tparam Target Writable 5x5 block view with its cell-to-diagonal and face-to-entry maps.
    /// @tparam Status Assembly status that includes the viscous diagnostic group.
    /// @param values Primitive values in owned cells and current MPI ghosts when the range
    /// reaches the interface faces.
    /// @param gradients Cell gradients with the same owned and ghost coverage as values.
    /// @param target Matrix entries to increment. Each inner face contributes to the diagonal
    /// and neighbour blocks of its locally owned rows.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param faces Half-open range of local inner face IDs, including MPI interfaces if selected.
    /// The default covers all inner faces. Use end = -1 to extend the range to the end.
    template<class Values, class Gradients, class Target, class Status>
    void add_inner_jacobian_async(const Values& values, const Gradients& gradients, Target target,
                                  Status& status, FaceRange faces = {}) const {
        faces = validate_inner<true>(values, gradients, target, faces);
        const auto flags = status.template device_flags<DiagnosticGroup>(plan_->execution_space_instance());
        submit_inner<true>(values, gradients, target, flags, faces);
    }

    /// @brief Queues one Jacobian contribution to the owner's diagonal block per boundary face.
    /// @tparam Values Readable five-component pack of cell-centred primitive variables.
    /// @tparam Gradients Readable 15-component pack of Cartesian cell gradients.
    /// @tparam Target Writable 5x5 block view with entry maps for the plan's mesh.
    /// @tparam Boundary Finalized physical boundary manager with a compressible thermal model.
    /// @tparam Linearization Device-callable policy returning the outward flux derivative per
    /// unit area with respect to the owner's conservative variables.
    /// @tparam Status Assembly status that includes the viscous diagnostic group.
    /// @param values Primitive values in owned cells.
    /// @param gradients Cell gradients in owned cells.
    /// @param target Matrix whose owner diagonal blocks are incremented atomically.
    /// @param boundary Manager supplying conditions and geometry from the same mesh and patch
    /// catalog, on the same execution instance as the plan.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param time Finite physical time at which to sample boundary profiles. Use the same
    /// time as for the corresponding residual.
    /// @param linearize Boundary derivative policy. WallLinearization uses analytic relations
    /// on walls and symmetry faces and finite differences for other conditions.
    template<class Values, class Gradients, class Target, class Boundary, class Linearization = WallLinearization, class Status>
    void add_boundary_jacobian_async(const Values& values, const Gradients& gradients, Target target,
                                     const Boundary& boundary, Status& status, 
                                     Real time = 0, Linearization linearize = {}) const {
        validate<true>(values, gradients, target, plan_->mesh_view().sizes.n_own);
        detail::validate_boundary(*plan_, boundary, time);
        const auto flags = status.template device_flags<DiagnosticGroup>(plan_->execution_space_instance());
        submit_boundary<true>(values, gradients, target, boundary, flags, linearize, time);
    }

    /// @brief Queues the inner and boundary Jacobian contributions of the outward viscous flux.
    /// @tparam Values Readable five-component pack of cell-centred primitive variables.
    /// @tparam Gradients Readable 15-component pack of Cartesian cell gradients.
    /// @tparam Target Writable 5x5 block view with its cell-to-diagonal and face-to-entry maps.
    /// @tparam Boundary Finalized physical boundary manager with a compressible thermal model.
    /// @tparam Linearization Device-callable policy returning a boundary flux Jacobian per unit area.
    /// @tparam Status Assembly status that includes the viscous diagnostic group.
    /// @param values Primitive values in owned cells and current MPI ghosts.
    /// @param gradients Cell gradients in owned cells and current MPI ghosts.
    /// @param target Matrix whose locally owned diagonal and neighbour blocks are incremented.
    /// @param boundary Manager supplying boundary conditions and geometry on the plan's
    /// mesh, patch numbering and execution instance.
    /// @param status Open assembly batch shared by both submissions.
    /// @param time Finite physical time at which to sample boundary profiles.
    /// @param linearize Policy used for the physical boundary contributions.
    template<class Values, class Gradients, class Target, class Boundary, class Linearization = WallLinearization, class Status>
    void add_jacobian_async(const Values& values, const Gradients& gradients, Target target,
                            const Boundary& boundary, Status& status, 
                            Real time = 0, Linearization linearize = {}) const {
        add_inner_jacobian_async(values, gradients, target, status);
        add_boundary_jacobian_async(values, gradients, target, boundary, status, time, linearize);
    }

private:
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>; ///< Writable flags for viscous kernels.

    const Plan* plan_;       ///< Borrowed plan supplying the mesh, patch catalog and execution instance.
    Properties properties_;  ///< Stored policy for face transport coefficients.
    EOS eos_;                ///< Stored equation of state for inner-face Jacobian columns.
    Real bulk_;              ///< Uniform bulk viscosity.

    /// @brief Checks input pack coverage and the selected destination before launch.
    /// @tparam Jacobian True to validate matrix blocks and entry maps, false to validate a residual pack.
    /// @param values Cell primitive pack.
    /// @param gradients Cartesian cell gradient pack.
    /// @param target Matrix block view or residual pack to validate.
    /// @param count Minimum number of readable cells, including ghosts when the range requires them.
    template<bool Jacobian, class Values, class Gradients, class Target>
    void validate(const Values& values, const Gradients& gradients, const Target& target, LocalIndex count) const {
        const auto n = static_cast<std::size_t>(count);
        const auto sizes = plan_->mesh_view().sizes;
        transport::detail::validate_pack<Exec, 5, false>(values, n);
        transport::detail::validate_pack<Exec, 15, false>(gradients, n);
        if constexpr (Jacobian) {
            assembly::validate_blocks<Exec, 5, 5>(target.blocks);
            assembly::validate_face_entries<Exec>(target.entries, sizes);
        } else {
            transport::detail::validate_pack<Exec, 5, true>(target, static_cast<std::size_t>(sizes.n_own));
            transport::detail::reject_exact_alias(values, target);
            transport::detail::reject_exact_alias(gradients, target);
        }
    }

    /// @brief Resolves the inner face range and validates the required cell coverage.
    /// @tparam Jacobian True for matrix assembly, false for residual accumulation.
    /// @tparam Values Readable cell primitive pack.
    /// @tparam Gradients Readable Cartesian cell gradient pack.
    /// @tparam Target Writable block matrix or residual pack.
    /// @param values Cell primitive values.
    /// @param gradients Cartesian cell gradients.
    /// @param target Destination for the owned rows.
    /// @param faces Requested half-open range of local inner faces.
    /// @return Validated face range with explicit bounds.
    template<bool Jacobian, class Values, class Gradients, class Target>
    FaceRange validate_inner(const Values& values, const Gradients& gradients, const Target& target, FaceRange faces) const {
        const auto sizes = plan_->mesh_view().sizes;
        faces = checked_inner_range(faces, sizes.n_inner_faces);
        const LocalIndex count = faces.end > sizes.n_internal_faces ? sizes.n_cells : sizes.n_own;
        validate<Jacobian>(values, gradients, target, count);
        return faces;
    }

    /// @brief Launches one work item per owned cell to gather its selected inner faces.
    /// @tparam Jacobian True for matrix assembly, false for residual accumulation.
    /// @tparam Values Readable cell primitive pack.
    /// @tparam Gradients Readable Cartesian cell gradient pack.
    /// @tparam Target Writable block matrix or residual pack.
    /// @param values Cell primitive values with the coverage needed by faces.
    /// @param gradients Cell gradients with the same coverage as values.
    /// @param target Destination for the owned rows.
    /// @param flags Writable flags for reporting viscous errors.
    /// @param faces Validated half-open range of local inner faces.
    template<bool Jacobian, class Values, class Gradients, class Target>
    void submit_inner(const Values& values, const Gradients& gradients, Target target, Flags flags, FaceRange faces) const {
        if (faces.begin == faces.end) return;

        const auto mesh = plan_->mesh_view();
        const auto& exec = plan_->execution_space_instance();
        const detail::Fields inputs{values, gradients};
        using Rows = detail::InnerRows<Jacobian, Space, Real, Accumulator, Target, decltype(inputs),
                                       Properties, EOS, Flags>;
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
        mpi::guarded([&] {
            Kokkos::parallel_for(Jacobian ? "viscous/inner_jacobian" : "viscous/inner_residual",
                Policy(exec, 0, mesh.sizes.n_own),
                Rows{detail::stencil_data(mesh, plan_->connectivity_view()), target, inputs,
                     properties_, eos_, flags, faces, bulk_});
        });
    }

    /// @brief Launches one work item per physical boundary face.
    /// @tparam Jacobian True for diagonal block assembly, false for residual accumulation.
    /// @tparam Values Readable cell primitive pack.
    /// @tparam Gradients Readable Cartesian cell gradient pack.
    /// @tparam Target Writable block matrix or residual pack.
    /// @tparam Boundary Finalized physical boundary manager.
    /// @tparam Linearization Policy that computes the boundary flux derivative.
    /// @param values Cell primitive values covering the owned cells.
    /// @param gradients Cell gradients covering the owned cells.
    /// @param target Destination for the atomic owner updates.
    /// @param boundary Manager supplying face geometry, conditions and the boundary model.
    /// @param flags Writable flags for reporting viscous errors.
    /// @param linearize Derivative policy used by the Jacobian work items.
    /// @param time Time passed to the boundary profiles.
    template<bool Jacobian, class Values, class Gradients, class Target, class Boundary, class Linearization>
    void submit_boundary(const Values& values, const Gradients& gradients, Target target, const Boundary& boundary,
                         Flags flags, Linearization linearize, Real time) const {
        const detail::Fields inputs{values, gradients};
        const auto areas = plan_->mesh_view().geometry.face_area;
        using Faces = detail::BoundaryFaces<Jacobian, Real, Accumulator, Target, decltype(inputs), Properties,
            typename Boundary::model_type, Linearization, Flags, decltype(areas)>;
        boundary.for_each_face_async(Faces{target, inputs, properties_, boundary.model(), linearize, flags, bulk_, areas},
                                     time);
    }
};

/// @brief Deduces Exec and Real from the plan and uses the default accumulator precision.
template<class Exec, class Real, class Properties, class EOS>
ViscousOperator(const OperatorPlan<Exec, Real>&, Properties, EOS, Real = {}) ->
    ViscousOperator<Exec, Real, Properties, EOS>;

} // namespace krona::transport::viscous