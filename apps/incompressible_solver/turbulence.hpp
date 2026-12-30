#pragma once

#include "../snapshot_writer.hpp"
#include <krona/boundary/context.hpp>
#include <krona/boundary/physical/config.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/transport/incompressible/config.hpp>

namespace krona::apps::incompressible_solver {

/// @brief Reads an optional value only when fluid enters through a pressure outlet.
struct BackflowProfile {
    ComputeReal value; ///< Signed working variable or the missing-inflow marker.

    /// @brief Keeps an omitted value valid for outflow.
    /// @param input Working variable prescribed for reverse flow, if any.
    explicit BackflowProfile(std::optional<ComputeReal> input)
        : value(input.value_or(Kokkos::quiet_NaN_v<ComputeReal>)) {}

    /// @brief Lets convection report a missing value on incoming faces.
    /// @param face Incoming face selected by the corrected flux.
    /// @return Signed value, or NaN when no backflow data were supplied.
    KOKKOS_INLINE_FUNCTION ComputeReal operator()([[maybe_unused]] const boundary::FaceContext<ComputeReal>& face) const {
        return value;
    }
};

/// @brief Uses the same no-slip patches for wall distance and wall output.
struct WallPatches {
    std::vector<std::uint8_t> labelled; ///< One flag per patch in mesh order.
    bool unlabelled = false;            ///< Common condition for faces without a label.

    /// @brief Selects walls from the physical conditions and computes cell distances.
    /// @param host,connectivity,geometry Host mesh and its auxiliary data.
    /// @param bc Physical patches, including any CSV overrides.
    /// @param options Inlet values and wall distance method.
    /// @param comm Mesh communicator.
    void prepare(const mesh::host::MeshPart& host, mesh::host::MeshAuxConnectivity& connectivity,
                 mesh::host::MeshAuxGeometry& geometry, const boundary::physical::Configuration& bc,
                 const transport::incompressible::TurbulenceConfiguration& options, mpi::CommView comm);
};

/// @brief Owns reusable output buffers for quantities derived from the accepted fields.
class TurbulenceOutput {
    using Exec = execution::ExecutionSpace;
    using Space = Exec::memory_space;
    using Scalar = fields::FieldStorage<StorageReal, 1, Exec>;

public:
    /// @brief Registers cell and boundary quantities with the snapshot writer.
    /// @param exec Instance used by the flow solver.
    /// @param host Local mesh with grouped faces.
    /// @param walls Patch flags used for wall distance.
    /// @param writer Writer borrowing the fields until the final snapshot.
    TurbulenceOutput(const Exec& exec, const mesh::host::MeshPart& host, const WallPatches& walls,
                     SnapshotWriter<Exec>& writer);

    /// @brief Computes viscosity and wall data only when a snapshot is due.
    /// @param mesh,geometry Mesh normals and wall-normal cell heights.
    /// @param gradient Velocity derivatives including boundary samples.
    /// @param eddy Current dynamic eddy viscosity.
    /// @param rho,mu Constant density and molecular dynamic viscosity.
    void refresh(mesh::device::MeshView<Space> mesh, mesh::device::AuxGeometryView<Space> geometry,
                 fields::FieldStorage<StorageReal, 9, Exec>::view_type gradient,
                 fields::FieldStorage<ComputeReal, 1, Exec>::const_view_type eddy, ComputeReal rho, ComputeReal mu);

private:
    Exec exec_;                                        ///< Same instance as the snapshot transfers.
    Kokkos::View<std::uint8_t*, Space> wall_;          ///< One flag per boundary face.
    Scalar viscosity_;                                 ///< Dynamic eddy viscosity in output precision.
    Scalar ratio_;                                     ///< Eddy viscosity divided by molecular viscosity.
    fields::FieldStorage<StorageReal, 3, Exec> shear_; ///< Tangential force per area exerted on the wall.
    Scalar friction_;                                  ///< Friction velocity.
    Scalar y_plus_;                                    ///< Owner height in wall units.
};

} // namespace krona::apps::incompressible_solver
