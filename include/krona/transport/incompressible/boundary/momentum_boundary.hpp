#pragma once

#include <krona/boundary/geometry_view.hpp>
#include <krona/boundary/patches.hpp>
#include <krona/boundary/physical/conditions.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/physical/relations.hpp>
#include <krona/boundary/physical/state.hpp>
#include <krona/math/vector3.hpp>
#include <krona/mpi/error.hpp>
#include <krona/transport/incompressible/boundary/detail/common.hpp>
#include <krona/transport/incompressible/status.hpp>
#include <krona/transport/scalar/detail/views.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Atomically adds an increment to a matrix or RHS entry and flags nonfinite or unrepresentable updates.
/// @tparam View Writable rank-one Kokkos view of floating-point entries.
/// @tparam Real Floating-point type of the incoming increment.
/// @tparam Flags Writable device flags containing the incompressible diagnostic group.
/// @param view Destination storage to increment.
/// @param index Entry index in `view`.
/// @param increment Contribution to add.
/// @param flags Batch diagnostics flagged with `AssemblyFlag::BadSystem` on invalid conversion or sum.
template<class View, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void atomic_add_checked(View view, std::size_t index, Real increment, Flags flags) {
    using Value = typename View::non_const_value_type;
    const Value value = static_cast<Value>(increment);
    if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(value)) {
        flags.set(AssemblyFlag::BadSystem);
        return;
    }
    const Value previous = Kokkos::atomic_fetch_add(&view(index), value);
    if (!Kokkos::isfinite(previous + value)) flags.set(AssemblyFlag::BadSystem);
}

/// @brief Checks that a positive diagonal coefficient stays finite and strictly positive after conversion.
/// @tparam Value Floating-point type stored in the target matrix slice.
/// @tparam Real Floating-point type of the computed diagonal coefficient.
/// @param diagonal Computed nonnegative diagonal contribution.
/// @return True when `diagonal` is finite, nonnegative, and (if nonzero) remains strictly positive in `Value`.
template<class Value, class Real>
KOKKOS_INLINE_FUNCTION bool representable_diagonal(Real diagonal) {
    if (!Kokkos::isfinite(diagonal) || diagonal < Real{0}) return false;
    const Value stored = static_cast<Value>(diagonal);
    if (!Kokkos::isfinite(stored)) return false;
    return !(diagonal > Real{0}) || stored > Value{0};
}

/// @brief Runs optional host validation on a velocity correction or its underlying gradients.
/// @tparam Exec Kokkos execution space that will execute the boundary kernels.
/// @tparam Correction Velocity correction policy passed to `add_momentum_boundary_async`.
/// @param correction Correction instance to check.
/// @param n_own Number of owned cells on this rank.
template<class Exec, class Correction>
void validate_velocity_correction(const Correction& correction, std::size_t n_own) {
    if constexpr (requires { correction.template validate<Exec>(n_own); }) {
        mpi::guarded([&] { correction.template validate<Exec>(n_own); });
    } else if constexpr (requires { correction.x; correction.y; correction.z; }) {
        const auto check = [&](const auto& part) {
            if constexpr (requires { part.gradients.template validate<Exec>(n_own); })
                part.gradients.template validate<Exec>(n_own);
            else if constexpr (requires { part.template validate<Exec>(n_own); })
                part.template validate<Exec>(n_own);
        };
        mpi::guarded([&] {
            check(correction.x);
            check(correction.y);
            check(correction.z);
        });
    }
}

/// @brief Device functor that assembles the shared momentum diagonal and three component RHSs on one patch.
/// @tparam Space Kokkos memory space of the mesh geometry views.
/// @tparam Real Floating-point type used for face geometry and viscous flux arithmetic.
/// @tparam Target `MomentumSystemView` (or duck-typed equivalent) holding `values`, `rhs_x/y/z`, and `entries.diagonal`.
/// @tparam Condition Concrete physical condition stored on the active patch.
/// @tparam Viscosity Device-callable returning dynamic viscosity `mu` for a `boundary::FaceContext<Real>`.
/// @tparam PrevVelocity Device-callable returning previous-iteration cell velocity from a `std::size_t` cell ID.
/// @tparam NormalSpeed Device-callable returning signed outward normal speed at a `boundary::FaceContext<Real>`.
/// @tparam Correction Device-callable returning the explicit tangential velocity increment at a face context.
/// @tparam Flags Writable device flags containing the incompressible diagnostic group.
template<class Space, class Real, class Target, class Condition, class Viscosity,
         class PrevVelocity, class NormalSpeed, class Correction, class Flags>
struct MomentumBoundaryKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh geometry used to build boundary face contexts.
    Target target;                          ///< Shared matrix coefficient slice, three RHS views, and diagonal map.
    Condition condition;                    ///< Physical boundary condition assigned to the active patch.
    Viscosity viscosity;                    ///< Provider returning dynamic viscosity `mu >= 0` at each face.
    PrevVelocity prev_velocity;             ///< Reader returning the previous-iteration cell velocity vector.
    NormalSpeed normal_speed;               ///< Provider returning signed outward normal velocity at outlets.
    Correction correction;                  ///< Provider returning the explicit tangential velocity increment.
    Flags flags;                            ///< Batch diagnostics for the open assembly submission.
    Real time;                              ///< Physical evaluation time passed to profile providers.

    /// @brief Adds the boundary viscous contribution for one face to its owner cell row.
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if constexpr (!is_incompressible_condition<Numeric, Real>) {
            flags.set(AssemblyFlag::BadBoundary);
        } else {
            if (!Kokkos::isfinite(c.distance) || !(c.distance > Real{0}) ||
                !Kokkos::isfinite(c.area) || c.area < Real{0}) {
                flags.set(AssemblyFlag::BadBoundary);
                return;
            }
            const Real mu = static_cast<Real>(viscosity(c));
            if (!Kokkos::isfinite(mu) || mu < Real{0}) {
                flags.set(AssemblyFlag::BadViscosity);
                return;
            }
            const auto delta = math::cast<Real>(correction(c));
            if (!math::isfinite(delta)) {
                flags.set(AssemblyFlag::BadCorrection);
                return;
            }

            const std::size_t owner = static_cast<std::size_t>(c.owner);
            const Real mu_area = mu * c.area;

            if constexpr (is_no_slip_wall<Numeric, Real> ||
                          std::is_same_v<Numeric, boundary::physical::VelocityInlet<Real>>) {
                if (!math::isfinite(numeric.velocity)) {
                    flags.set(AssemblyFlag::BadBoundary);
                    return;
                }
                const auto rel = boundary::physical::no_slip_relation(c, numeric.velocity, delta);
                const Real diagonal = -mu_area * rel.gradient_owner.data[0][0];
                const auto rhs = rel.gradient_constant * mu_area;
                add_row(owner, diagonal, rhs);
            } else if constexpr (is_slip_or_symmetry<Numeric, Real>) {
                math::Vector3<Real> wall{};
                if constexpr (std::is_same_v<Numeric, boundary::physical::SlipWall<Real>>) {
                    wall = numeric.velocity;
                    if (!math::isfinite(wall)) {
                        flags.set(AssemblyFlag::BadBoundary);
                        return;
                    }
                }
                const auto u_prev = math::cast<Real>(prev_velocity(owner));
                if (!math::isfinite(u_prev)) {
                    flags.set(AssemblyFlag::BadSystem);
                    return;
                }
                const auto rel = boundary::physical::slip_relation(c, wall, delta);
                const Real diagonal = mu_area / c.distance;
                // Add diagonal*u_prev explicitly so the matrix stays isotropic while the deferred
                // operator diagonal*(I - n*n^T) remains positive semi-definite.
                const auto rhs = u_prev * diagonal + rel.normal_gradient(u_prev) * mu_area;
                add_row(owner, diagonal, rhs);
            } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<Real>>) {
                const Real un = static_cast<Real>(normal_speed(c));
                if (!Kokkos::isfinite(un)) {
                    flags.set(AssemblyFlag::BadBoundary);
                    return;
                }
                // Outflow carries zero normal velocity gradient; reverse flow applies the backflow velocity.
                if (un >= Real{0}) return;
                math::Vector3<Real> backflow_velocity{};
                if (!try_outlet_backflow_velocity(condition, c, un, backflow_velocity)) {
                    flags.set(AssemblyFlag::BadBackflow);
                    return;
                }
                const auto rel = boundary::physical::no_slip_relation(c, backflow_velocity, delta);
                const Real diagonal = -mu_area * rel.gradient_owner.data[0][0];
                const auto rhs = rel.gradient_constant * mu_area;
                add_row(owner, diagonal, rhs);
            }
        }
    }

private:
    /// @brief Checks representability and atomically accumulates one face's diagonal and 3 RHS terms.
    /// @param owner Owned cell index receiving the boundary contribution.
    /// @param diagonal Nonnegative isotropic diagonal coefficient.
    /// @param rhs Three Cartesian right-hand side contributions.
    KOKKOS_INLINE_FUNCTION void add_row(std::size_t owner, Real diagonal, math::Vector3<Real> rhs) const {
        using Value = typename decltype(target.values)::non_const_value_type;
        if (!representable_diagonal<Value>(diagonal) || !math::isfinite(rhs)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        atomic_add_checked(target.values, target.entries.diagonal(owner), diagonal, flags);
        atomic_add_checked(target.rhs_x, owner, rhs.x, flags);
        atomic_add_checked(target.rhs_y, owner, rhs.y, flags);
        atomic_add_checked(target.rhs_z, owner, rhs.z, flags);
    }
};

} // namespace detail

/// @brief Computes outward normal velocity on a centroid boundary face from signed mass flux and face density.
/// @tparam Flux Device-callable returning signed outward mass flow rate `m_f` for a centroid face context.
/// @tparam Density Device-callable returning positive face density `rho_f` for a face context.
/// @details Intended for centroid-based callers such as `add_momentum_boundary_async()`, where `c.area`
/// matches the full face area over which `flux(c)` is integrated.
template<class Flux, class Density>
struct FluxNormalSpeed {
    Flux flux;       ///< Signed outward mass flow rate provider.
    Density density; ///< Positive face density provider.

    /// @brief Evaluates `m_f / (rho_f * A_f)` at a centroid boundary face.
    /// @tparam Real Floating-point type of the face context and result.
    /// @param c Centroid boundary face context supplying full face area and evaluation time.
    /// @return Signed outward normal velocity, or quiet NaN if any input is nonfinite or nonpositive.
    template<class Real>
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c) const {
        return detail::normal_speed_from_mass_rate(
            static_cast<Real>(flux(c)), static_cast<Real>(density(c)), c.area);
    }
};

/// @brief Builds a `FluxNormalSpeed` provider from mass-flux and density providers.
/// @tparam Flux Device-callable returning signed outward mass flow rate `m_f`.
/// @tparam Density Device-callable returning positive face density `rho_f`.
/// @param flux Mass-flux provider.
/// @param density Density provider.
/// @return `FluxNormalSpeed<Flux, Density>` wrapping `flux` and `density`.
template<class Flux, class Density>
[[nodiscard]] KOKKOS_INLINE_FUNCTION FluxNormalSpeed<Flux, Density>
flux_normal_speed(Flux flux, Density density) {
    return {flux, density};
}

/// @brief Computes outward normal velocity on a boundary face from the owner-cell velocity vector.
/// @tparam Velocity Device-callable taking a `std::size_t` cell ID and returning `math::Vector3<...>`.
template<class Velocity>
struct CellNormalSpeed {
    Velocity velocity; ///< Owner-cell velocity reader.

    /// @brief Projects the owner cell velocity onto the outward unit face normal.
    /// @tparam Real Floating-point type of the face context and result.
    /// @param c Boundary face context supplying `owner` and unit normal components.
    /// @return Signed outward normal velocity `dot(u_owner, n)`.
    template<class Real>
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c) const {
        const auto u = math::cast<Real>(velocity(static_cast<std::size_t>(c.owner)));
        return u.dot(boundary::physical::normal(c));
    }
};

/// @brief Builds a `CellNormalSpeed` provider from an owner-cell velocity reader.
/// @tparam Velocity Device-callable taking `std::size_t` cell index and returning `math::Vector3<...>`.
/// @param velocity Owner-cell velocity reader.
/// @return `CellNormalSpeed<Velocity>` wrapping `velocity`.
template<class Velocity>
[[nodiscard]] KOKKOS_INLINE_FUNCTION CellNormalSpeed<Velocity>
cell_normal_speed(Velocity velocity) {
    return {velocity};
}

/// @brief Borrows the shared momentum matrix slice, three component RHS views, and the entry map.
/// @tparam Values Writable rank-one matrix coefficient view indexed by native entry ID.
/// @tparam RhsX Writable rank-one RHS view for the x-momentum equation (owned cells; strided allowed).
/// @tparam RhsY Writable rank-one RHS view for the y-momentum equation (owned cells; strided allowed).
/// @tparam RhsZ Writable rank-one RHS view for the z-momentum equation (owned cells; strided allowed).
/// @tparam Entries Entry map exposing a rank-one `diagonal` view indexed by owned cell ID.
template<class Values, class RhsX, class RhsY, class RhsZ, class Entries>
struct MomentumSystemView {
    Values values;   ///< Shared matrix coefficients assembled for all three velocity components.
    RhsX rhs_x;      ///< Right-hand side for the x-momentum component.
    RhsY rhs_y;      ///< Right-hand side for the y-momentum component.
    RhsZ rhs_z;      ///< Right-hand side for the z-momentum component.
    Entries entries; ///< Entry map providing `diagonal(cell)` indices into `values`.
};

/// @brief Assembles viscous momentum boundary contributions into one shared matrix diagonal and three RHS views.
/// @tparam Target `MomentumSystemView` (or duck-typed equivalent) holding `values`, `rhs_x/y/z`, and `entries.diagonal`.
/// @tparam Boundary Instantiation of `boundary::physical::Manager`.
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam Viscosity Device-callable returning dynamic viscosity `mu >= 0` for a `boundary::FaceContext<Real>`.
/// @tparam PrevVelocity Device-callable taking a `std::size_t` owned cell ID and returning `math::Vector3<...>`.
/// @tparam NormalSpeed Device-callable returning signed outward normal speed at a `boundary::FaceContext<Real>`.
/// @tparam Correction Device-callable returning the explicit tangential velocity increment at a face context.
/// @param target Initialized shared matrix slice, three RHS views, and diagonal entry map.
/// @param boundary Finalized physical boundary manager for the local mesh.
/// @param status Open diagnostic batch on the boundary manager's execution instance.
/// @param viscosity Dynamic viscosity provider sampled at each boundary face.
/// @param prev_velocity Previous-iteration owner-cell velocity reader used by `SlipWall` and `Symmetry`.
/// @param normal_speed Outward normal speed provider used at `PressureOutlet` to detect backflow.
/// @param correction Explicit tangential velocity increment (defaults to zero).
/// @param time Evaluation time passed to profile providers.
/// @details Reuses `boundary::physical::no_slip_relation` for no-slip walls, `VelocityInlet`, and valid
/// `PressureOutlet` backflow, and reuses `boundary::physical::slip_relation` for `SlipWall` and `Symmetry`
/// using an isotropic shared diagonal `mu * area / distance` and positive-semidefinite deferred RHS
/// `mu * area / distance * (u_prev - n * dot(n, u_prev + delta - u_wall))`.
template<class Target, class Boundary, class Status, class Viscosity, class PrevVelocity,
         class NormalSpeed, class Correction = boundary::physical::ZeroVelocityIncrement>
void add_momentum_boundary_async(Target target, const Boundary& boundary, Status& status,
                                 Viscosity viscosity, PrevVelocity prev_velocity,
                                 NormalSpeed normal_speed, Correction correction = {},
                                 std::type_identity_t<detail::boundary_real_t<Boundary>> time = 0) {
    using Exec = std::remove_cvref_t<decltype(boundary.execution_space())>;
    using Space = typename Boundary::memory_space;
    using Real = detail::boundary_real_t<Boundary>;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    mpi::guarded([&] {
        mpi::require(std::isfinite(time), "Incompressible boundary: time must be finite");
        const auto rows = boundary.layout().owned_cells();
        scalar::detail::validate_output<Exec>(target.values, target.values.extent(0));
        scalar::detail::validate_output<Exec>(target.rhs_x, rows);
        scalar::detail::validate_output<Exec>(target.rhs_y, rows);
        scalar::detail::validate_output<Exec>(target.rhs_z, rows);
        mpi::require(target.rhs_x.extent(0) == rows && target.rhs_y.extent(0) == rows &&
                         target.rhs_z.extent(0) == rows && target.entries.diagonal.extent(0) == rows,
                     "Incompressible boundary: incompatible momentum system slice/entry map");
        static_assert(Kokkos::SpaceAccessibility<Exec, typename decltype(target.entries.diagonal)::memory_space>::accessible,
                      "Incompressible boundary: diagonal entry map is not accessible from execution space");
        detail::validate_velocity_correction<Exec>(correction, rows);

        const auto& exec = boundary.execution_space();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/momentum_boundary", Policy(exec, range.begin, range.end),
                detail::MomentumBoundaryKernel<Space, Real, Target, C, Viscosity, PrevVelocity,
                                               NormalSpeed, Correction, Flags>{
                    boundary.geometry_view(), target, condition, viscosity,
                    prev_velocity, normal_speed, correction, flags, time});
        });
    });
}

} // namespace krona::transport::incompressible
