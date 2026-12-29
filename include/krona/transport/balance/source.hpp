#pragma once

#include <krona/mesh/device/mesh_view.hpp>
#include <krona/transport/assembly/validation.hpp>
#include <krona/transport/balance/detail/source_jacobian.hpp>
#include <krona/transport/balance/providers.hpp>
#include <krona/transport/balance/detail/components.hpp>
#include <krona/transport/balance/detail/source.hpp>

namespace krona::transport::balance {

/// @brief Integrates scalar and vector sources and their local derivatives.
/// The operator borrows the mesh volumes. Each submission updates only owned cells.
/// @tparam Exec Kokkos execution space that runs the source kernel.
/// @tparam Real Floating-point type used to compute the integrated source.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal>
class SourceOperator {
    using Mesh = mesh::device::MeshView<typename Exec::memory_space>;
    using Volumes = decltype(Mesh{}.geometry.cell_volume);

public:
    /// @brief Borrows the cell volumes from a mesh with attached cell geometry.
    /// @param mesh Mesh with one volume per owned cell.
    /// @param exec Execution instance shared with the assembly status.
    explicit SourceOperator(Mesh mesh, Exec exec = {})
        : volumes_(mesh.geometry.cell_volume), owned_(static_cast<std::size_t>(mesh.sizes.n_own)), exec_(exec) {
        execution::require_kokkos();
        mpi::require(mesh.sizes.n_own >= 0 && mesh.has(mesh::device::MeshData::CellGeometry),
                     "Transport source: attach owned cell volumes");
        transport::detail::validate_view<Exec>(volumes_, owned_);
    }

    /// @brief Queues output[cell] += source(cell) * volume[cell] on the operator's execution instance.
    /// Keep the mesh, output and provider data available until the batch completes.
    /// @tparam Output Writable rank-one floating-point view indexed by local cell ID.
    /// @tparam Source Device-callable provider of source density. Defaults to a constant zero source.
    /// @tparam Status Assembly status that includes the balance diagnostic group.
    /// @param output RHS or residual with space for every owned cell. Existing entries are incremented.
    /// @param status Open diagnostic batch on the same execution instance.
    /// @param source Source density to evaluate in each owned cell.
    template<class Output, class Source = UniformSource<Real>, class Status>
    void add_async(Output output, Status& status, Source source = {}) const {
        transport::detail::validate_output<Exec>(output, owned_);
        transport::detail::validate_provider<Exec>(source, owned_);
        const auto flags = status.template device_flags<DiagnosticGroup>(exec_);
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        mpi::guarded([&] {
            Kokkos::parallel_for("transport/add_source", Policy(exec_, 0, owned_),
                detail::AddSource<Real, Volumes, Output, Source, decltype(flags)>{volumes_, output, source, flags});
        });
    }

    /// @brief Adds V*S to the residual and -V*dS/dq to the diagonal in one pass.
    /// @tparam Target Writable scalar system for an increment solve.
    /// @tparam Status Open batch that includes the balance group.
    /// @tparam Source Device provider returning a LinearizedSource for each owned cell.
    /// @param target Matrix entries and residual to increment.
    /// @param status Diagnostics on this operator's execution instance.
    /// @param source Reads the current iterate. Keep its inputs alive until the batch ends.
    template<class Target, class Status, class Source>
    void add_linearized_async(Target target, Status& status, Source source) const {
        transport::detail::validate_output<Exec>(target.rhs, owned_);
        transport::detail::validate_output<Exec>(target.values, target.values.extent(0));
        assembly::validate_diagonal<Exec>(target.entries, owned_);
        transport::detail::validate_provider<Exec>(source, owned_);
        const auto flags = status.template device_flags<DiagnosticGroup>(exec_);
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        mpi::guarded([&] {
            Kokkos::parallel_for("transport/add_linearized_source", Policy(exec_, 0, owned_),
                detail::AddSource<Real, Volumes, Target, Source, decltype(flags), true>{volumes_, target, source, flags});
        });
    }

    /// @brief Adds several volume sources in one pass, sampling source(cell) once.
    /// @tparam Group Diagnostic group with a BadSystem slot.
    /// @tparam InvalidSource Slot set for nonfinite source samples.
    /// @tparam Components Writable floating-point descriptors created by fields::pack.
    /// @tparam Status Diagnostic batch registering Group.
    /// @tparam Source Device provider returning an indexable value with one entry per component.
    /// @param output Disjoint, initialized components covering all owned cells.
    /// @param status Open batch using the operator's execution instance.
    /// @param source Provider of densities in pack order. Keep its data and the output views alive until completion.
    template<class Group = DiagnosticGroup, auto InvalidSource = detail::BadSource,
             class... Components, class Status, class Source>
    void add_components_async(fields::ComponentPack<Components...> output, Status& status, Source source) const {
        transport::detail::validate_provider<Exec>(source, owned_);
        const auto flags = status.template device_flags<Group>(exec_);
        detail::add_component_sources<Real, InvalidSource>(exec_, volumes_, owned_, output, source, flags);
    }

    /// @brief Adds -V * dS/dq for an increment solve with residual R = V*S - sum(outward fluxes).
    /// @details The caller evaluates derivatives at the same state as the residual and supplies any
    /// chain rule for its chosen unknowns. Only the selected diagonal blocks are incremented.
    /// @tparam Target Block view with equation rows, variable columns and a diagonal entry map.
    /// @tparam Status Open batch registering balance::DiagnosticGroup.
    /// @tparam Derivative Device callable returning math::StaticMatrix<T, Rows, Columns> per cell.
    /// @param target Initialized block view, possibly a rectangular subblock.
    /// @param status Batch on this operator's execution instance.
    /// @param derivative Derivatives per unit volume. Keep the provider storage alive until completion.
    template<class Target, class Status, class Derivative>
    void add_jacobian_async(Target target, Status& status, Derivative derivative) const {
        using Block = std::remove_cvref_t<decltype(derivative(std::size_t{}))>;
        assembly::validate_blocks<Exec, Block::rows, Block::cols>(target.blocks);
        assembly::validate_diagonal<Exec>(target.entries, owned_);
        transport::detail::validate_provider<Exec>(derivative, owned_);
        const auto flags = status.template device_flags<DiagnosticGroup>(exec_);
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        mpi::guarded([&] {
            Kokkos::parallel_for("transport/add_source_jacobian", Policy(exec_, 0, owned_),
                detail::AddSourceJacobian<Real, Volumes, Target, Derivative, decltype(flags)>{
                    volumes_, target, derivative, flags});
        });
    }

private:
    Volumes volumes_;   ///< Borrowed mesh cell volumes.
    std::size_t owned_; ///< Number of owned cells to update.
    Exec exec_;         ///< Execution instance used to launch the source kernel.
};

} // namespace krona::transport::balance
