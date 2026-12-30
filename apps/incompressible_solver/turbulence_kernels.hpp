#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/transport/turbulence/wall_units.hpp>

namespace krona::apps::incompressible_solver::detail {

/// @brief Packs viscosity for output and evaluates wall quantities at boundary entries.
struct SampleTurbulence {
    using Exec = execution::ExecutionSpace;
    using Space = Exec::memory_space;
    using Scalar = fields::FieldStorage<StorageReal, 1, Exec>::view_type;
    using Real = ComputeReal;

    mesh::device::MeshView<Space> mesh;                            ///< Normals and face offsets.
    mesh::device::AuxGeometryView<Space> geometry;                 ///< Normal owner-to-face distances.
    fields::FieldStorage<StorageReal, 9, Exec>::view_type du;      ///< Velocity gradient at each boundary face.
    fields::FieldStorage<Real, 1, Exec>::const_view_type eddy;     ///< Current eddy viscosity.
    Real rho;                                                      ///< Density.
    Real mu;                                                       ///< Molecular dynamic viscosity.
    Kokkos::View<const std::uint8_t*, Space> wall;                 ///< No-slip mask in boundary order.
    Scalar viscosity;                                              ///< Eddy viscosity in snapshot precision.
    Scalar ratio;                                                  ///< Eddy to molecular viscosity ratio.
    fields::FieldStorage<StorageReal, 3, Exec>::view_type shear;   ///< Tangential stress on the wall.
    Scalar friction;                                               ///< Friction velocity.
    Scalar y_plus;                                                 ///< Dimensionless wall distance.

    /// @brief Writes one row and counts values that cannot be saved.
    /// @param i Extended cell index.
    /// @param invalid Number of invalid values in this reduction.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, std::size_t& invalid) const {
        viscosity(i) = static_cast<StorageReal>(eddy(i));
        ratio(i) = static_cast<StorageReal>(eddy(i) / mu);
        if (!Kokkos::isfinite(viscosity(i)) || !Kokkos::isfinite(ratio(i))) ++invalid;
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        if (i < cells) return;
        const auto b = i - cells;
        const auto f = static_cast<std::size_t>(mesh.sizes.n_inner_faces) + b;
        transport::turbulence::WallUnits<Real> value{};
        if (wall(b)) {
            const auto& g = mesh.geometry;
            const math::Vector3<GeometryReal> n{g.face_normal_x(f), g.face_normal_y(f), g.face_normal_z(f)};
            const numerics::viscous::VelocityGradient<Real> gradient{
                du(i, 0), du(i, 1), du(i, 2), du(i, 3), du(i, 4), du(i, 5), du(i, 6), du(i, 7), du(i, 8)};
            value = transport::turbulence::wall_units(gradient, n, static_cast<Real>(geometry.face_normal_dist(f)), rho, mu);
            if (!value.valid) ++invalid;
        }
        const auto tau = math::cast<StorageReal>(value.shear);
        shear(b, 0) = tau.x;
        shear(b, 1) = tau.y;
        shear(b, 2) = tau.z;
        friction(b) = static_cast<StorageReal>(value.friction_velocity);
        y_plus(b) = static_cast<StorageReal>(value.y_plus);
        if (!math::isfinite(tau) || !Kokkos::isfinite(friction(b)) || !Kokkos::isfinite(y_plus(b))) ++invalid;
    }
};

} // namespace krona::apps::incompressible_solver::detail
