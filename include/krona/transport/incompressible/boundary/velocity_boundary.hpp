#pragma once

#include <krona/boundary/patches.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/transport/incompressible/boundary/detail/common.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>

#include <cmath>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Populates extended boundary face slots of `(u_x, u_y, u_z)` for one physical patch.
/// @tparam Space Memory space of the borrowed boundary geometry.
/// @tparam Real Floating-point arithmetic type.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical condition stored on the active patch.
/// @tparam Ux Writable extended x-velocity view.
/// @tparam Uy Writable extended y-velocity view.
/// @tparam Uz Writable extended z-velocity view.
/// @tparam Correction Explicit tangential velocity increment provider.
/// @tparam Flags Writable device flags for `DiagnosticGroup`.
/// @details Works for both nonthermal and thermal `boundary::physical::Manager` models without
/// requiring a heat-flux law or touching pressure boundary slots.
template<class Space, class Real, class CondReal, class Condition,
         class Ux, class Uy, class Uz, class Correction, class Flags>
struct FillVelocityBoundaryKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh boundary geometry.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    Condition condition;                    ///< Physical boundary condition for the active patch.
    Ux u_x;                                 ///< Extended x-velocity view.
    Uy u_y;                                 ///< Extended y-velocity view.
    Uz u_z;                                 ///< Extended z-velocity view.
    Correction correction;                  ///< Explicit tangential velocity increment provider.
    Flags flags;                            ///< Batch diagnostics.
    Real time;                              ///< Evaluation time passed to profile providers.

    /// @brief Evaluates and stores the physical face velocity at `c.extended_index`.
    /// @param face Local boundary face index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Storage = typename Ux::non_const_value_type;
        const auto c = geometry.template context<Real>(face, time);
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if (c.owner < 0 || c.owner >= n_own || !Kokkos::isfinite(c.distance) || !(c.distance > Real{0})) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        const auto delta = math::cast<Real>(correction(c));
        if (!math::isfinite(delta)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }

        const std::size_t o = static_cast<std::size_t>(c.owner);
        const math::Vector3<Real> u_o{
            static_cast<Real>(u_x(o)), static_cast<Real>(u_y(o)), static_cast<Real>(u_z(o))};
        math::Vector3<Real> u_face{};

        if constexpr (is_no_slip_wall<Numeric, CondReal> ||
                      std::is_same_v<Numeric, boundary::physical::VelocityInlet<CondReal>>) {
            u_face = math::cast<Real>(numeric.velocity);
            if (!math::isfinite(u_face)) {
                flags.set(AssemblyFlag::BadBoundary);
                return;
            }
        } else if constexpr (is_slip_or_symmetry<Numeric, CondReal>) {
            math::Vector3<Real> wall{};
            if constexpr (std::is_same_v<Numeric, boundary::physical::SlipWall<CondReal>>) {
                wall = math::cast<Real>(numeric.velocity);
                if (!math::isfinite(wall)) {
                    flags.set(AssemblyFlag::BadBoundary);
                    return;
                }
            }
            if (!math::isfinite(u_o)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            u_face = boundary::physical::slip_relation(c, wall, delta).face_value(u_o);
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<CondReal>>) {
            if (!math::isfinite(u_o)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const auto reconstructed = u_o + delta;
            const Real u_n = reconstructed.dot(boundary::physical::normal(c));
            if (u_n < Real{0}) {
                if (!try_outlet_backflow_velocity(condition, c, u_n, u_face)) {
                    flags.set(AssemblyFlag::BadBackflow);
                    return;
                }
            } else {
                u_face = reconstructed;
            }
        } else {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }

        const Storage sx = static_cast<Storage>(u_face.x);
        const Storage sy = static_cast<Storage>(u_face.y);
        const Storage sz = static_cast<Storage>(u_face.z);
        if (!math::isfinite(u_face) || !Kokkos::isfinite(sx) || !Kokkos::isfinite(sy) || !Kokkos::isfinite(sz)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        u_x(c.extended_index) = sx;
        u_y(c.extended_index) = sy;
        u_z(c.extended_index) = sz;
    }
};

} // namespace detail

/// @brief Fills the boundary-face slots of a velocity field from physical boundary conditions.
/// @tparam Boundary Finalized physical boundary manager for the velocity field.
/// @tparam Ux Writable extended x-velocity view.
/// @tparam Uy Writable extended y-velocity view.
/// @tparam Uz Writable extended z-velocity view.
/// @tparam Status Open diagnostic batch registering `DiagnosticGroup`.
/// @tparam Correction Explicit tangential velocity increment provider.
/// @param boundary Physical boundary manager used to evaluate the velocity.
/// @param u_x,u_y,u_z Velocity components with the adjacent cell values already populated.
/// @param status Diagnostic batch on the same execution instance as the boundary manager.
/// @param correction Explicit tangential velocity correction.
/// @param time Physical evaluation time passed to profile providers.
template<class Boundary, class Ux, class Uy, class Uz, class Status,
         class Correction = boundary::physical::ZeroVelocityIncrement>
void fill_velocity_boundary_async(
    const Boundary& boundary, Ux u_x, Uy u_y, Uz u_z, Status& status, Correction correction = {},
    std::type_identity_t<detail::boundary_real_t<Boundary>> time = 0) {
    using Exec = typename Status::execution_space;
    using Space = typename Boundary::memory_space;
    using Real = detail::boundary_real_t<Boundary>;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;

    mpi::guarded([&] {
        const auto& exec = status.execution_space_instance();
        mpi::require(boundary.execution_space() == exec,
                     "Incompressible velocity boundary: boundary execution instance mismatch");
        mpi::require(std::isfinite(time), "Incompressible velocity boundary: time must be finite");
        const auto required = boundary.required_field_size();
        transport::detail::validate_output<Exec>(u_x, required);
        transport::detail::validate_output<Exec>(u_y, required);
        transport::detail::validate_output<Exec>(u_z, required);
        const auto owned = boundary.layout().owned_cells();
        detail::validate_velocity_correction<Exec>(correction, owned);

        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        const auto geometry = boundary.geometry_view();
        boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/fill_velocity_boundary", Policy(exec, range.begin, range.end),
                detail::FillVelocityBoundaryKernel<Space, Real, Real, C, Ux, Uy, Uz, Correction, decltype(flags)>{
                    geometry, static_cast<LocalIndex>(owned), condition, u_x, u_y, u_z, correction, flags, time});
        });
    });
}

} // namespace krona::transport::incompressible
