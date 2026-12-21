#pragma once

#include <krona/transport/operator_plan.hpp>

namespace krona::transport::viscous {

/// @brief Mesh plan with a host patch catalog for viscous assembly.
/// @tparam Exec Kokkos execution space used for validation and kernel launches.
/// @tparam Real Floating-point type used by the viscous operator.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal>
class ViscousPlan : public OperatorPlan<Exec, Real> {
    using Base = OperatorPlan<Exec, Real>;

public:
    /// @brief Borrows the supplied mesh and builds the patch catalog from its host layout.
    /// @param host Host mesh partition providing patch metadata and boundary owner IDs.
    /// @param mesh Device mesh view with `FiniteVolume` data and grouped faces.
    /// @param connectivity Complete `CellFaces` connectivity for owned cells.
    /// @param comm Communicator matching the mesh partition.
    /// @param exec Execution instance used for validation and kernel launches.
    /// @param geometry Optional auxiliary geometry view.
    ViscousPlan(const mesh::host::MeshPart& host, typename Base::Mesh mesh,
                typename Base::Connectivity connectivity, mpi::CommView comm, Exec exec = {},
                typename Base::Geometry geometry = {})
        : Base(host, mesh, connectivity, comm, exec, geometry) {}
};

} // namespace krona::transport::viscous
