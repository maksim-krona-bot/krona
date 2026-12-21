#pragma once

#include <krona/transport/operator_plan.hpp>

namespace krona::transport::scalar::convection {

/// @brief Mesh plan for scalar convection on grouped faces, including skewed meshes.
/// @tparam Exec Kokkos execution space used for validation and kernel launches.
/// @tparam Real Floating-point type used by the convection operator.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal>
class ConvectionPlan : public OperatorPlan<Exec, Real> {
    using Base = OperatorPlan<Exec, Real>;

public:
    /// @brief Borrows face geometry and the cell-to-face lists for owned rows.
    /// @param mesh Device mesh view with `FaceCells`, `FaceGeometry`, and grouped faces.
    /// @param connectivity Complete `CellFaces` connectivity for owned cells.
    /// @param comm Communicator matching the mesh partition.
    /// @param exec Execution instance used for validation and kernel launches.
    /// @param geometry Optional auxiliary geometry view; convection does not require cached diffusion metrics.
    ConvectionPlan(typename Base::Mesh mesh, typename Base::Connectivity connectivity,
                   mpi::CommView comm, Exec exec = {}, typename Base::Geometry geometry = {})
        : Base(mesh, connectivity, comm, exec, geometry) {}
};

} // namespace krona::transport::scalar::convection
