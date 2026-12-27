#pragma once

#include <krona/transport/assembly/validation.hpp>

#include <krona/boundary/scalar/manager.hpp>
#include <krona/transport/scalar/convection/detail/kernels.hpp>
#include <krona/transport/scalar/convection/detail/validation.hpp>

#include <type_traits>
#include <utility>

namespace krona::transport::scalar::convection {

/// @brief Adds finite-volume convection of one scalar using a supplied mass flow rate.
/// The matrix uses donor-cell upwind with the mass rate held fixed. Reconstruction adds an explicit RHS term.
/// The residual follows r = b - A*phi, so each face contributes minus the outward scalar flux.
/// Each add call increments existing storage. The caller initializes it, manages the halo exchange,
/// and checks the diagnostic batch after submitting the work.
/// @tparam Exec Kokkos execution space used by the plan and its kernels.
/// @tparam Real Floating-point type used to evaluate face fluxes.
/// @tparam Rule CentroidIntegration or a device rule providing points and area weights by face.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal, class Rule = CentroidIntegration>
class ConvectionOperator {
    using Space = typename Exec::memory_space;                               ///< Memory space of the borrowed mesh views.
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>; ///< Local cell or face iteration policy.
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;                 ///< Writable diagnostics passed to device functors.
public:
    using execution_space = Exec;                   ///< Execution space used for submissions.
    using memory_space = Space;                     ///< Memory space of the assembly views.
    using plan_type = ConvectionPlan<Exec, Real>;   ///< Validated stencil plan type.

    /// @brief Retains the validated plan and its borrowed mesh views.
    /// @param plan Plan for the mesh on which the operator will run.
    /// @param quadrature Face integration rule covering all local face IDs when using quadrature.
    explicit ConvectionOperator(plan_type plan, Rule quadrature = {})
        : plan_(std::move(plan)), quadrature_(std::move(quadrature)) {
        if constexpr (!std::is_same_v<Rule, CentroidIntegration>)
            mpi::require(quadrature_.size() == static_cast<std::size_t>(plan_.mesh_view().sizes.n_faces),
                         "Scalar convection: quadrature must cover every local face");
    }

    /// @brief Returns the rule used by flux assembly and any matching limiter checks.
    /// @return Const reference to the stored integration rule.
    [[nodiscard]] const Rule& integration_rule() const noexcept { return quadrature_; }

    /// @brief Adds the matrix and RHS contributions from all local faces.
    /// @tparam Target Writable scalar CSR or diagonal component of a block system.
    /// @tparam Boundary Scalar boundary manager for the same mesh.
    /// @tparam Flux Callable returning the signed mass flow rate through a face.
    /// @tparam Reconstruction Policy providing the donor-side face increment.
    /// @tparam Inflow Policy supplying the transported scalar where mass enters the domain.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized matrix and RHS with the matching face-entry map.
    /// @param boundary Conditions for the physical boundary patches.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param flux Integrated mass rate, positive along the owner-outward normal.
    /// @param reconstruction Optional high-order increment. Keep its inputs alive and current.
    /// @param inflow Values sampled only on boundary faces with inward flow.
    /// @param time Evaluation time passed to the face providers.
    template<class Target, class Boundary, class Flux, class Reconstruction = NoReconstruction,
             class Inflow = FixedValueInflow, class Status>
    void add_system_async(Target target, const Boundary& boundary, Status& status, Flux flux,
                          Reconstruction reconstruction = {}, const Inflow& inflow = {}, Real time = 0) const {
        assemble_system<true>(target, boundary, status, flux, reconstruction, inflow, time);
    }

    /// @brief Adds the system contributions from a selected range of inner faces.
    /// @tparam Target Writable scalar CSR or diagonal component of a block system.
    /// @tparam Flux Callable returning the signed mass rate through each selected face.
    /// @tparam Reconstruction Policy providing the donor-side face increment.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized matrix and RHS with the full face-entry map.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param faces Half-open local face interval. Use {} for all inner faces.
    /// @param flux Integrated mass rate in the face orientation.
    /// @param reconstruction Optional high-order increment. All inputs read by this range must be ready.
    /// @param time Evaluation time passed to the face providers.
    template<class Target, class Flux, class Reconstruction = NoReconstruction, class Status>
    void add_inner_system_async(Target target, Status& status, FaceRange faces, Flux flux,
                                Reconstruction reconstruction = {}, Real time = 0) const {
        assemble_inner_system<true>(target, status, faces, flux, reconstruction, time);
    }

    /// @brief Adds outflow matrix terms and boundary RHS terms from all physical patches.
    /// @tparam Target Writable scalar CSR or diagonal component of a block system.
    /// @tparam Boundary Scalar boundary manager for the same mesh.
    /// @tparam Flux Callable returning the signed mass rate through each boundary face.
    /// @tparam Reconstruction Policy providing the cell-side increment at outflow.
    /// @tparam Inflow Policy supplying the transported scalar at inflow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized matrix and RHS with the matching face-entry map.
    /// @param boundary Conditions for the physical boundary patches.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param flux Integrated mass rate, positive out of the domain.
    /// @param reconstruction Optional high-order increment at outflow.
    /// @param inflow Values sampled on faces with inward flow.
    /// @param time Evaluation time passed to the face providers.
    template<class Target, class Boundary, class Flux, class Reconstruction = NoReconstruction,
             class Inflow = FixedValueInflow, class Status>
    void add_boundary_system_async(Target target, const Boundary& boundary, Status& status, Flux flux,
                                   Reconstruction reconstruction = {}, const Inflow& inflow = {}, Real time = 0) const {
        assemble_boundary_system<true>(target, boundary, status, flux, reconstruction, inflow, time);
    }

    /// @brief Adds only matrix coefficients from all local faces.
    /// @tparam Target Writable scalar matrix slice with its row and face entry maps.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized matrix coefficients to increment, with their matching entry maps.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param time Physical evaluation time passed to the providers.
    template<class Target, class Boundary, class Flux, class Status>
    void add_jacobian_async(Target target, const Boundary& boundary, Status& status, Flux flux, Real time = 0) const {
        assemble_system<false>(target, boundary, status, flux, NoReconstruction{}, FixedValueInflow{}, time);
    }

    /// @brief Adds only matrix coefficients from a selected inner-face range.
    /// @tparam Target Writable scalar matrix slice with its row and face entry maps.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized matrix coefficients to increment, with their matching entry maps.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param faces Half-open local inner-face interval. An end of -1 selects through the last inner face at public entry points.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param time Physical evaluation time passed to the providers.
    template<class Target, class Flux, class Status>
    void add_inner_jacobian_async(Target target, Status& status, FaceRange faces, Flux flux, Real time = 0) const {
        assemble_inner_system<false>(target, status, faces, flux, NoReconstruction{}, time);
    }

    /// @brief Adds only matrix coefficients from boundary faces.
    /// @tparam Target Writable scalar matrix slice with its row and face entry maps.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized matrix coefficients to increment, with their matching entry maps.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param time Physical evaluation time passed to the providers.
    template<class Target, class Boundary, class Flux, class Status>
    void add_boundary_jacobian_async(Target target, const Boundary& boundary, Status& status, Flux flux, Real time = 0) const {
        assemble_boundary_system<false>(target, boundary, status, flux, NoReconstruction{}, FixedValueInflow{}, time);
    }

    /// @brief Adds the negative outward scalar flux from all local faces to the owned residual.
    /// @tparam Field Rank-one scalar view covering owned and MPI ghost cells.
    /// @tparam Output Writable rank-one residual view covering the owned cells.
    /// @tparam Boundary Scalar boundary manager for the same mesh.
    /// @tparam Flux Callable returning the signed mass flow rate through a face.
    /// @tparam Reconstruction Policy providing the donor-side face increment.
    /// @tparam Inflow Policy supplying the transported scalar at inflow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param field Cell-centre values with current MPI ghosts.
    /// @param output Owned residual to increment. Keep it disjoint from the field and provider inputs.
    /// @param boundary Conditions for the physical boundary patches.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param flux Integrated mass rate in the face orientation.
    /// @param reconstruction Optional high-order increment relative to the upwind value.
    /// @param inflow Values sampled on boundary faces with inward flow.
    /// @param time Evaluation time passed to the face providers.
    template<class Field, class Output, class Boundary, class Flux, class Reconstruction = NoReconstruction,
             class Inflow = FixedValueInflow, class Status>
    void add_residual_async(Field field, Output output, const Boundary& boundary, Status& status,
                            Flux flux, Reconstruction reconstruction = {}, const Inflow& inflow = {},
                            Real time = 0) const {
        mpi::guarded([&] {
            validate_inputs(boundary, flux, reconstruction, time);
            assembly::validate_residual<Exec>(field, output, cell_count(), owned_rows());
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            submit_inner_residual(field, output, flags, all_inner_faces(), flux, reconstruction, time);
            submit_boundary_residual(field, output, boundary, flags, flux, reconstruction, inflow, time);
        });
    }

    /// @brief Adds the negative outward scalar flux from a selected range of inner faces.
    /// @tparam Field Rank-one scalar view with storage for owned and MPI ghost cells.
    /// @tparam Output Writable rank-one residual view covering the owned cells.
    /// @tparam Flux Callable returning the signed mass rate through each selected face.
    /// @tparam Reconstruction Policy providing the donor-side face increment.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param field Cell-centre values. Only the entries read in the selected range must be ready.
    /// @param output Owned residual to increment. Keep it disjoint from the field and provider inputs.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param faces Half-open local face interval. Use {} for all inner faces.
    /// @param flux Integrated mass rate in the face orientation.
    /// @param reconstruction Optional high-order increment. Its inputs must be ready for the selected faces.
    /// @param time Evaluation time passed to the face providers.
    template<class Field, class Output, class Flux, class Reconstruction = NoReconstruction, class Status>
    void add_inner_residual_async(Field field, Output output, Status& status, FaceRange faces,
                                  Flux flux, Reconstruction reconstruction = {}, Real time = 0) const {
        mpi::guarded([&] {
            faces = checked_inner_range(faces, plan_.mesh_view().sizes.n_inner_faces);
            detail::validate_time(time);
            detail::validate_providers(plan_, flux, reconstruction, false);
            assembly::validate_residual<Exec>(field, output, cell_count(), owned_rows());
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            if (faces.begin == faces.end)
                return;
            submit_inner_residual(field, output, flags, faces, flux, reconstruction, time);
        });
    }

    /// @brief Adds the negative outward scalar flux from all physical boundary patches.
    /// @tparam Field Rank-one scalar view covering the owned cells.
    /// @tparam Output Writable rank-one residual view covering the owned cells.
    /// @tparam Boundary Scalar boundary manager for the same mesh.
    /// @tparam Flux Callable returning the signed mass rate through each boundary face.
    /// @tparam Reconstruction Policy providing the cell-side increment at outflow.
    /// @tparam Inflow Policy supplying the transported scalar at inflow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param field Cell-centre values. The base field only needs to cover owned cells.
    /// @param output Owned residual to increment. Keep it disjoint from the field and provider inputs.
    /// @param boundary Conditions for the physical boundary patches.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param flux Integrated mass rate, positive out of the domain.
    /// @param reconstruction Optional high-order increment at outflow, with its own input views.
    /// @param inflow Values sampled on faces with inward flow.
    /// @param time Evaluation time passed to the face providers.
    template<class Field, class Output, class Boundary, class Flux, class Reconstruction = NoReconstruction,
             class Inflow = FixedValueInflow, class Status>
    void add_boundary_residual_async(Field field, Output output, const Boundary& boundary, Status& status,
                                     Flux flux, Reconstruction reconstruction = {}, const Inflow& inflow = {},
                                     Real time = 0) const {
        mpi::guarded([&] {
            validate_inputs(boundary, flux, reconstruction, time);
            assembly::validate_residual<Exec>(field, output, owned_rows(), owned_rows());
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            submit_boundary_residual(field, output, boundary, flags, flux, reconstruction, inflow, time);
        });
    }

    /// @brief Adds the change in RHS or residual due to reconstruction on all local faces.
    /// Start each correction update from the frozen upwind RHS or residual. Reassemble the base
    /// terms when the mass rate changes.
    /// @tparam Output Writable rank-one view covering the owned cells.
    /// @tparam Boundary Scalar boundary manager for the same mesh.
    /// @tparam Flux Callable returning the mass rate used for the base terms.
    /// @tparam Reconstruction Policy providing the donor-side face increment.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param output Owned RHS or residual to increment.
    /// @param boundary Manager providing the physical patch ranges.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param flux Integrated mass rate used in the base terms.
    /// @param reconstruction High-order increment relative to the upwind value.
    /// @param time Evaluation time passed to the face providers.
    template<class Output, class Boundary, class Flux, class Reconstruction, class Status>
    void add_correction_async(Output output, const Boundary& boundary, Status& status, Flux flux,
                              Reconstruction reconstruction, Real time = 0) const {
        mpi::guarded([&] {
            validate_inputs(boundary, flux, reconstruction, time);
            transport::detail::validate_output<Exec>(output, owned_rows());
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            submit_inner_correction(output, flags, all_inner_faces(), flux, reconstruction, time);
            submit_boundary_correction(output, boundary, flags, flux, reconstruction, time);
        });
    }

    /// @brief Adds the explicit reconstruction correction from a selected range of inner faces.
    /// @tparam Output Writable rank-one view covering the owned cells.
    /// @tparam Flux Callable returning the mass rate used for the base terms.
    /// @tparam Reconstruction Policy providing the donor-side face increment.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param output Owned RHS or residual to increment.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param faces Half-open local face interval. Use {} for all inner faces.
    /// @param flux Integrated mass rate used in the base terms.
    /// @param reconstruction High-order increment with current inputs for the selected faces.
    /// @param time Evaluation time passed to the face providers.
    template<class Output, class Flux, class Reconstruction, class Status>
    void add_inner_correction_async(Output output, Status& status, FaceRange faces, Flux flux,
                                    Reconstruction reconstruction, Real time = 0) const {
        mpi::guarded([&] {
            faces = checked_inner_range(faces, plan_.mesh_view().sizes.n_inner_faces);
            detail::validate_time(time);
            detail::validate_providers(plan_, flux, reconstruction, false);
            transport::detail::validate_output<Exec>(output, owned_rows());
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            if (faces.begin == faces.end)
                return;
            submit_inner_correction(output, flags, faces, flux, reconstruction, time);
        });
    }

    /// @brief Adds the reconstruction correction on boundary faces with outward flow.
    /// @tparam Output Writable rank-one view covering the owned cells.
    /// @tparam Boundary Scalar boundary manager for the same mesh.
    /// @tparam Flux Callable returning the mass rate used for the base terms.
    /// @tparam Reconstruction Policy providing the cell-side increment at outflow.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param output Owned RHS or residual to increment.
    /// @param boundary Manager providing the physical patch ranges.
    /// @param status Open diagnostic batch on the plan's execution instance.
    /// @param flux Integrated mass rate used in the base terms.
    /// @param reconstruction High-order increment from the adjacent cell to the face.
    /// @param time Evaluation time passed to the face providers.
    template<class Output, class Boundary, class Flux, class Reconstruction, class Status>
    void add_boundary_correction_async(Output output, const Boundary& boundary, Status& status,
                                       Flux flux, Reconstruction reconstruction, Real time = 0) const {
        mpi::guarded([&] {
            validate_inputs(boundary, flux, reconstruction, time);
            transport::detail::validate_output<Exec>(output, owned_rows());
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            submit_boundary_correction(output, boundary, flags, flux, reconstruction, time);
        });
    }

    /// @brief Returns the validated plan used by this operator.
    /// @return Const reference to the stored convection plan.
    [[nodiscard]] const plan_type& plan() const noexcept { return plan_; }

    /// @brief Returns the execution instance on which the kernels are queued.
    /// @return Const reference to the plan's execution instance.
    [[nodiscard]] const Exec& execution_space_instance() const noexcept { return plan_.execution_space_instance(); }

private:
    /// @brief Validates inputs and dispatches the inner and boundary assembly.
    /// @tparam AddRhs Whether the submission includes known RHS contributions.
    /// @tparam Target Writable scalar matrix or system slice with its row and face entry maps.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @tparam Inflow Policy supplying the scalar value carried into the domain.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized coefficient storage and the matching entry maps.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param inflow Prescribed inflow value provider.
    /// @param time Physical evaluation time passed to the providers.
    template<bool AddRhs, class Target, class Boundary, class Flux, class Reconstruction,
             class Inflow, class Status>
    void assemble_system(Target target, const Boundary& boundary, Status& status, Flux flux,
                          Reconstruction reconstruction, const Inflow& inflow, Real time) const {
        mpi::guarded([&] {
            validate_inputs(boundary, flux, reconstruction, time, AddRhs);
            assembly::validate_system<Exec, AddRhs>(target, plan_.mesh_view().sizes);
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            submit_inner_system<AddRhs>(target, flags, all_inner_faces(), flux, reconstruction, time);
            submit_boundary_system<AddRhs>(target, boundary, flags, flux, reconstruction, inflow, time);
        });
    }

    /// @brief Checks the selected face range and dispatches its row assembly.
    /// @tparam AddRhs Whether the submission includes known RHS contributions.
    /// @tparam Target Writable scalar matrix or system slice with its row and face entry maps.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized coefficient storage and the matching entry maps.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param faces Half-open local inner-face interval. An end of -1 selects through the last inner face at public entry points.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    template<bool AddRhs, class Target, class Flux, class Reconstruction, class Status>
    void assemble_inner_system(Target target, Status& status, FaceRange faces, Flux flux,
                                Reconstruction reconstruction, Real time) const {
        mpi::guarded([&] {
            const auto sizes = plan_.mesh_view().sizes;
            faces = checked_inner_range(faces, sizes.n_inner_faces);
            detail::validate_time(time);
            detail::validate_providers(plan_, flux, reconstruction, false, AddRhs);
            assembly::validate_system<Exec, AddRhs>(target, sizes);
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            if (faces.begin == faces.end)
                return;
            submit_inner_system<AddRhs>(target, flags, faces, flux, reconstruction, time);
        });
    }

    /// @brief Validates the boundary inputs and dispatches patch contributions.
    /// @tparam AddRhs Whether the submission includes known RHS contributions.
    /// @tparam Target Writable scalar matrix or system slice with its row and face entry maps.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @tparam Inflow Policy supplying the scalar value carried into the domain.
    /// @tparam Status Assembly status that includes the scalar diagnostic group.
    /// @param target Initialized coefficient storage and the matching entry maps.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param status Open assembly batch on the plan's execution instance.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param inflow Prescribed inflow value provider.
    /// @param time Physical evaluation time passed to the providers.
    template<bool AddRhs, class Target, class Boundary, class Flux, class Reconstruction,
             class Inflow, class Status>
    void assemble_boundary_system(Target target, const Boundary& boundary, Status& status, Flux flux,
                                   Reconstruction reconstruction, const Inflow& inflow, Real time) const {
        mpi::guarded([&] {
            validate_inputs(boundary, flux, reconstruction, time, AddRhs);
            assembly::validate_system<Exec, AddRhs>(target, plan_.mesh_view().sizes);
            const auto flags = status.template device_flags<DiagnosticGroup>(execution_space_instance());
            submit_boundary_system<AddRhs>(target, boundary, flags, flux, reconstruction, inflow, time);
        });
    }

    plan_type plan_; ///< Local mesh stencil and execution instance.
    [[no_unique_address]] Rule quadrature_; ///< Face integration rule used in spatial assembly.

    /// @brief Builds the borrowed mesh descriptor used by the inner-face kernels.
    /// @return `StencilData` borrowing mesh geometry and cell-to-face connectivity.
    auto stencil_data() const {
        return detail::stencil_data(plan_.mesh_view(), plan_.connectivity_view());
    }

    /// @brief Returns how many rows on this rank can be written.
    /// @return Number of owned cells (`n_own`).
    std::size_t owned_rows() const {
        return static_cast<std::size_t>(plan_.mesh_view().sizes.n_own);
    }

    /// @brief Returns the number of real cells, including MPI ghosts.
    /// @return Total real cell count (`n_cells`).
    std::size_t cell_count() const {
        return static_cast<std::size_t>(plan_.mesh_view().sizes.n_cells);
    }

    /// @brief Returns the half-open range of all local inner faces.
    /// @return `{0, n_inner_faces}`.
    FaceRange all_inner_faces() const {
        return {0, plan_.mesh_view().sizes.n_inner_faces};
    }

    /// @brief Checks providers and boundary compatibility with the plan.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    /// @param use_reconstruction Whether this operation reads reconstruction data.
    template<class Boundary, class Flux, class Reconstruction>
    void validate_inputs(const Boundary& boundary, const Flux& flux, const Reconstruction& reconstruction,
                         Real time, bool use_reconstruction = true) const {
        detail::validate_time(time);
        detail::validate_boundary(plan_.mesh_view(), boundary);
        detail::validate_providers(plan_, flux, reconstruction, true, use_reconstruction);
    }

    // Full and split calls use the same kernels. The full calls scan the inner faces once.
    /// @brief Queues one row kernel for the selected inner faces.
    /// @tparam AddRhs Whether the submission includes known RHS contributions.
    /// @tparam Target Writable scalar matrix or system slice with its row and face entry maps.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @param target Initialized coefficient storage and the matching entry maps.
    /// @param flags Writable diagnostics for the open batch.
    /// @param faces Validated half-open interval of local inner-face IDs.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    template<bool AddRhs, class Target, class Flux, class Reconstruction>
    void launch_inner_system(const Target& target, const Flags& flags, FaceRange faces, const Flux& flux,
                             const Reconstruction& reconstruction, Real time) const {
        const auto& exec = execution_space_instance();
        Kokkos::parallel_for("convection/add_rows", Policy(exec, 0, plan_.mesh_view().sizes.n_own),
            detail::AddRows<AddRhs, Space, Real, Target, Flux, Reconstruction, Flags, Rule>{
                stencil_data(), target, flux, reconstruction, flags, time, faces, quadrature_});
    }

    /// @brief Selects whether the inner row kernel needs the explicit RHS policy.
    /// @tparam AddRhs Whether the submission includes known RHS contributions.
    /// @tparam Target Writable scalar matrix or system slice with its row and face entry maps.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @param target Initialized coefficient storage and the matching entry maps.
    /// @param flags Writable diagnostics for the open batch.
    /// @param faces Validated half-open interval of local inner-face IDs.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    template<bool AddRhs, class Target, class Flux, class Reconstruction>
    void submit_inner_system(const Target& target, const Flags& flags, FaceRange faces, const Flux& flux,
                             const Reconstruction& reconstruction, Real time) const {
        if constexpr (AddRhs && detail::reconstructed<Reconstruction>)
            launch_inner_system<true>(target, flags, faces, flux, reconstruction, time);
        else
            launch_inner_system<false>(target, flags, faces, flux, NoReconstruction{}, time);
    }

    /// @brief Queues one system kernel per boundary patch.
    /// @tparam AddRhs Whether the submission includes known RHS contributions.
    /// @tparam Target Writable scalar matrix or system slice with its row and face entry maps.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @tparam Inflow Policy supplying the scalar value carried into the domain.
    /// @param target Initialized coefficient storage and the matching entry maps.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param flags Writable diagnostics for the open batch.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param inflow Prescribed inflow value provider.
    /// @param time Physical evaluation time passed to the providers.
    template<bool AddRhs, class Target, class Boundary, class Flux, class Reconstruction, class Inflow>
    void submit_boundary_system(const Target& target, const Boundary& boundary, const Flags& flags,
                                const Flux& flux, const Reconstruction& reconstruction, const Inflow& inflow,
                                Real time) const {
        const auto& exec = execution_space_instance();
        boundary.for_each_patch([&](auto range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("convection/add_boundary", Policy(exec, range.begin, range.end),
                detail::AddBoundary<AddRhs, Space, Real, Target, C, Flux, Reconstruction, Inflow, Flags, Rule>{
                    boundary.geometry_view(), target, condition, flux, reconstruction, inflow, flags, time, quadrature_});
        });
    }

    /// @brief Queues the residual kernel for inner-face contributions.
    /// @tparam Field Readable rank-one cell field, including any ghost values used by the kernel.
    /// @tparam Output Writable rank-one output in owned-cell order.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @param field Candidate cell-centred values in local mesh order.
    /// @param output Initialized owned-cell residual to increment.
    /// @param flags Writable diagnostics for the open batch.
    /// @param faces Validated half-open interval of local inner-face IDs.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    template<class Field, class Output, class Flux, class Reconstruction>
    void submit_inner_residual(const Field& field, const Output& output, const Flags& flags, FaceRange faces,
                               const Flux& flux, const Reconstruction& reconstruction, Real time) const {
        const auto& exec = execution_space_instance();
        Kokkos::parallel_for("convection/residual_rows", Policy(exec, 0, plan_.mesh_view().sizes.n_own),
            detail::ResidualRows<Space, Real, Field, Output, Flux, Reconstruction, Flags, Rule>{
                stencil_data(), field, output, flux, reconstruction, flags, time, faces, quadrature_});
    }

    /// @brief Queues one residual kernel per boundary patch.
    /// @tparam Field Readable rank-one cell field, including any ghost values used by the kernel.
    /// @tparam Output Writable rank-one output in owned-cell order.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @tparam Inflow Policy supplying the scalar value carried into the domain.
    /// @param field Candidate cell-centred values in local mesh order.
    /// @param output Initialized owned-cell residual to increment.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param flags Writable diagnostics for the open batch.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param inflow Prescribed inflow value provider.
    /// @param time Physical evaluation time passed to the providers.
    template<class Field, class Output, class Boundary, class Flux, class Reconstruction, class Inflow>
    void submit_boundary_residual(const Field& field, const Output& output, const Boundary& boundary,
                                  const Flags& flags, const Flux& flux, const Reconstruction& reconstruction,
                                  const Inflow& inflow, Real time) const {
        const auto& exec = execution_space_instance();
        boundary.for_each_patch([&](auto range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("convection/residual_boundary", Policy(exec, range.begin, range.end),
                detail::ResidualBoundary<Space, Real, Field, Output, C, Flux, Reconstruction, Inflow, Flags, Rule>{
                    boundary.geometry_view(), field, output, condition, flux, reconstruction, inflow, flags, time, quadrature_});
        });
    }

    /// @brief Queues the explicit correction on the selected inner faces.
    /// @tparam Output Writable rank-one output in owned-cell order.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @param output Initialized owned-cell right-hand side to increment.
    /// @param flags Writable diagnostics for the open batch.
    /// @param faces Validated half-open interval of local inner-face IDs.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    template<class Output, class Flux, class Reconstruction>
    void submit_inner_correction(const Output& output, const Flags& flags, FaceRange faces, const Flux& flux,
                                 const Reconstruction& reconstruction, Real time) const {
        if constexpr (detail::reconstructed<Reconstruction>) {
            const auto& exec = execution_space_instance();
            Kokkos::parallel_for("convection/correction_rows", Policy(exec, 0, plan_.mesh_view().sizes.n_own),
                detail::CorrectionRows<Space, Real, Output, Flux, Reconstruction, Flags, Rule>{
                    stencil_data(), output, flux, reconstruction, flags, time, faces, quadrature_});
        }
    }

    /// @brief Queues the explicit correction for the boundary faces.
    /// @tparam Output Writable rank-one output in owned-cell order.
    /// @tparam Boundary Scalar boundary manager for the same local mesh.
    /// @tparam Flux Device-callable provider of signed integrated face mass flow.
    /// @tparam Reconstruction Policy supplying the upwind face increment.
    /// @param output Initialized owned-cell right-hand side to increment.
    /// @param boundary Conditions for the local physical boundary patches.
    /// @param flags Writable diagnostics for the open batch.
    /// @param flux Signed mass flow rate along the owner-outward normal.
    /// @param reconstruction Upwind increment policy with current input values where used.
    /// @param time Physical evaluation time passed to the providers.
    template<class Output, class Boundary, class Flux, class Reconstruction>
    void submit_boundary_correction(const Output& output, const Boundary& boundary, const Flags& flags,
                                    const Flux& flux, const Reconstruction& reconstruction, Real time) const {
        if constexpr (detail::reconstructed<Reconstruction>) {
            const auto& exec = execution_space_instance();
            boundary.for_each_patch([&](auto range, const auto&) {
                Kokkos::parallel_for("convection/correction_boundary", Policy(exec, range.begin, range.end),
                    detail::CorrectionBoundary<Space, Real, Output, Flux, Reconstruction, Flags, Rule>{
                        boundary.geometry_view(), output, flux, reconstruction, flags, time, quadrature_});
            });
        }
    }
};

} // namespace krona::transport::scalar::convection
