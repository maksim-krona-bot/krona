#include "turbulence.hpp"
#include "turbulence_kernels.hpp"

#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/mesh_part.hpp>

namespace krona::apps::incompressible_solver {

void WallPatches::prepare(const mesh::host::MeshPart& host, mesh::host::MeshAuxConnectivity& connectivity,
                          mesh::host::MeshAuxGeometry& geometry, const boundary::physical::Configuration& bc,
                          const transport::incompressible::TurbulenceConfiguration& options, mpi::CommView comm) {
    namespace ph = boundary::physical;
    // Use the replicated catalog even on ranks with no local wall faces.
    const auto classify = [&](const auto& condition) {
        using Type = std::remove_cvref_t<decltype(condition)>;
        if constexpr (std::is_same_v<Type, ph::VelocityInlet<double>>)
            mpi::require(options.inlet.has_value(), "SA-neg: provide flow.turbulence.inlet for a velocity inlet");
        return ph::is_no_slip_wall<Type, double>;
    };
    const auto is_wall = [&](const ph::ConfigCondition& condition) {
        if (const auto* profile = std::get_if<ph::TabulatedConditionConfig>(&condition))
            return std::visit(classify, profile->numeric);
        return std::visit(classify, condition);
    };
    labelled.assign(host.patches.size(), 0);
    for (const auto& patch : bc.patches) {
        const auto id = static_cast<std::size_t>(patch.patch_id);
        mpi::require(id < host.patches.size() && host.patches[id].name == patch.name,
                     "SA-neg: boundary patch ID or name does not match the mesh");
        labelled[id] = static_cast<std::uint8_t>(is_wall(patch.condition));
    }
    unlabelled = bc.unlabelled && is_wall(*bc.unlabelled);
    const auto stats = geometry.add_wall_distance(host, connectivity, comm, labelled,
        {.method = options.wall_distance, .include_unlabelled = unlabelled});
    mpi::require(stats.converged, "SA-neg: wall distance did not converge");
    mpi::require(!stats.unreachable_owned, "SA-neg: every cell needs a reachable no-slip wall");
}

TurbulenceOutput::TurbulenceOutput(const Exec& exec, const mesh::host::MeshPart& host,
                                   const WallPatches& walls, SnapshotWriter<Exec>& writer)
    : exec_(exec),
      wall_(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "no_slip"),
            static_cast<std::size_t>(host.n_faces - host.n_inner_faces)),
      viscosity_("turbulent_viscosity", static_cast<std::size_t>(host.n_cells) + wall_.extent(0),
                 fields::FieldLocation::CellExtnd, exec),
      ratio_("turbulent_viscosity_ratio", viscosity_.size(), fields::FieldLocation::CellExtnd, exec),
      shear_("wall_shear_stress", wall_.extent(0), fields::FieldLocation::Custom, exec),
      friction_("friction_velocity", wall_.extent(0), fields::FieldLocation::Custom, exec),
      y_plus_("y_plus", wall_.extent(0), fields::FieldLocation::Custom, exec) {
    auto mask = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, wall_);
    for (std::size_t b = 0; b < wall_.extent(0); ++b) {
        const auto patch = host.face_patch[static_cast<std::size_t>(host.n_inner_faces) + b];
        mask(b) = patch == mesh::invalid_patch_id ? static_cast<std::uint8_t>(walls.unlabelled)
                                                  : walls.labelled[static_cast<std::size_t>(patch)];
    }
    Kokkos::deep_copy(exec, wall_, mask);
    exec.fence("SA-neg: uploaded wall mask");
    writer.add_field(viscosity_.name(), viscosity_.view());
    writer.add_field(ratio_.name(), ratio_.view());
    writer.add_boundary_field(shear_.name(), shear_.view());
    writer.add_boundary_field(friction_.name(), friction_.view());
    writer.add_boundary_field(y_plus_.name(), y_plus_.view());
}

void TurbulenceOutput::refresh(mesh::device::MeshView<Space> mesh, mesh::device::AuxGeometryView<Space> geometry,
                               fields::FieldStorage<StorageReal, 9, Exec>::view_type gradient,
                               fields::FieldStorage<ComputeReal, 1, Exec>::const_view_type eddy,
                               ComputeReal rho, ComputeReal mu) {
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    std::size_t invalid = 0;
    Kokkos::parallel_reduce("sa/snapshot", Policy(exec_, 0, viscosity_.size()),
        detail::SampleTurbulence{mesh, geometry, gradient, eddy, rho, mu, wall_, viscosity_.view(),
                                 ratio_.view(), shear_.view(), friction_.view(), y_plus_.view()}, invalid);
    mpi::require(invalid == 0, "SA-neg: invalid wall data or unrepresentable output");
}

} // namespace krona::apps::incompressible_solver
