#pragma once

#include <krona/boundary/patches.hpp>
#include <krona/boundary/physical/conditions.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/physical/relations.hpp>
#include <krona/boundary/scalar/conditions.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/math/vector3.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/numerics/time/derivative.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/incompressible/boundary/detail/common.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/scalar/detail/views.hpp>
#include <krona/transport/scalar/diffusion/face_flux.hpp>
#include <krona/transport/scalar/diffusion/stencil_data.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Zero-overhead policy tag omitting the Choi/Majumdar velocity under-relaxation lag term.
struct NoRelaxationLag {};

/// @brief Supplies the previous-iteration flux and velocity for consistent under-relaxation lagging.
/// @tparam Real Floating-point type storing the momentum under-relaxation factor `alpha_u`.
/// @tparam FluxView Readable rank-one view of previous face mass flow rates (`extent >= n_inner_faces`).
/// @tparam Ux Readable rank-one view of previous cell x-velocities (`extent >= n_cells`).
/// @tparam Uy Readable rank-one view of previous cell y-velocities (`extent >= n_cells`).
/// @tparam Uz Readable rank-one view of previous cell z-velocities (`extent >= n_cells`).
/// @details Adds `(1 - alpha_u) * (m_f^prev - rho_f * A_f * dot(u_bar_f^prev, n_f))` on interior and
/// MPI-interface faces so the converged steady solution is independent of `alpha_u`.
template<class Real, class FluxView, class Ux, class Uy, class Uz>
struct RelaxationLag {
    static_assert(std::is_floating_point_v<Real>);

    Real alpha_u = Real{1}; ///< Velocity under-relaxation factor in `(0, 1]`.
    FluxView mass_flux;     ///< Previous-iteration signed face mass flow rate `m_f^prev`.
    Ux u_x;                 ///< Previous-iteration x-velocity (owned plus MPI ghosts).
    Uy u_y;                 ///< Previous-iteration y-velocity (owned plus MPI ghosts).
    Uz u_z;                 ///< Previous-iteration z-velocity (owned plus MPI ghosts).
};

/// @brief Builds a `RelaxationLag` descriptor for consistent Rhie-Chow under-relaxation.
/// @tparam Real Floating-point type of `alpha_u`.
/// @tparam FluxView Readable rank-one view of previous signed face mass flow rates.
/// @tparam Ux Readable rank-one view of previous x-velocities.
/// @tparam Uy Readable rank-one view of previous y-velocities.
/// @tparam Uz Readable rank-one view of previous z-velocities.
/// @param alpha_u Momentum under-relaxation factor in `(0, 1]`.
/// @param mass_flux Previous-iteration signed face mass flow rates (`extent >= n_inner_faces`).
/// @param u_x Previous-iteration x-velocity (owned plus MPI ghosts).
/// @param u_y Previous-iteration y-velocity (owned plus MPI ghosts).
/// @param u_z Previous-iteration z-velocity (owned plus MPI ghosts).
/// @return `RelaxationLag` capturing the factor and borrowed views.
template<class Real, class FluxView, class Ux, class Uy, class Uz>
[[nodiscard]] RelaxationLag<Real, FluxView, Ux, Uy, Uz>
relaxation_lag(Real alpha_u, FluxView mass_flux, Ux u_x, Uy u_y, Uz u_z) {
    static_assert(std::is_floating_point_v<Real>);
    return {alpha_u, mass_flux, u_x, u_y, u_z};
}

/// @brief Zero-overhead policy tag omitting the Choi/Majumdar transient history lag term.
struct NoTransientLag {};

/// @brief Stores one accepted old time level's face mass flux, velocity, and density provider.
/// @tparam FluxView Readable rank-one view of signed face mass flow rates (`extent >= n_inner_faces`).
/// @tparam Ux Readable rank-one view of cell x-velocities (`extent >= n_cells`).
/// @tparam Uy Readable rank-one view of cell y-velocities (`extent >= n_cells`).
/// @tparam Uz Readable rank-one view of cell z-velocities (`extent >= n_cells`).
/// @tparam Density Device-callable returning positive face density `rho_f^j` for an interior face context.
template<class FluxView, class Ux, class Uy, class Uz, class Density>
struct TransientLevel {
    FluxView mass_flux; ///< Signed face mass flow rate `m_f^j` at this old time level.
    Ux u_x;             ///< Cell x-velocity at this old time level (owned plus MPI ghosts).
    Uy u_y;             ///< Cell y-velocity at this old time level (owned plus MPI ghosts).
    Uz u_z;             ///< Cell z-velocity at this old time level (owned plus MPI ghosts).
    Density density;    ///< Positive face density provider `rho_f^j` at this old time level.
};

/// @brief Bundles time-derivative weights with their matching accepted history levels.
/// @tparam Real Floating-point type stored in `numerics::time::Derivative`.
/// @tparam History Number of old time levels (`1` for `BackwardEuler`, `2` for `Bdf2`).
/// @tparam Level Instantiation of `TransientLevel`.
/// @details Adds `rho_f * d_bar_f * sum_{j>=1} (-w_j) * (m_f^j - rho_f^j * A_f * dot(u_bar_f^j, n_f))`
/// on interior and MPI-interface faces so the transient limit stays consistent as `dt -> 0`.
template<class Real, std::size_t History, class Level>
struct TransientLag {
    numerics::time::Derivative<Real, History> derivative; ///< Weights `{w_0, w_1, ..., w_H}` with `w_0 > 0`.
    Kokkos::Array<Level, History> levels;                 ///< Old time levels newest first (`levels[0]` pairs with `w_1`).
};

/// @brief Builds a `TransientLag` descriptor pairing `numerics::time::Derivative` with old time levels.
/// @tparam Real Floating-point type stored in `derivative`.
/// @tparam History Number of old time levels.
/// @tparam FluxView Readable rank-one view of signed face mass flow rates.
/// @tparam Ux Readable rank-one view of cell x-velocities.
/// @tparam Uy Readable rank-one view of cell y-velocities.
/// @tparam Uz Readable rank-one view of cell z-velocities.
/// @tparam Density Device-callable returning positive face density `rho_f^j`.
/// @param derivative Time-derivative weights from `BackwardEuler` or `Bdf2`.
/// @param levels Array of `History` old time levels ordered newest first.
/// @return `TransientLag` value suitable for capture inside Kokkos kernels.
template<class Real, std::size_t History, class FluxView, class Ux, class Uy, class Uz, class Density>
[[nodiscard]] TransientLag<Real, History, TransientLevel<FluxView, Ux, Uy, Uz, Density>>
transient_lag(numerics::time::Derivative<Real, History> derivative,
              Kokkos::Array<TransientLevel<FluxView, Ux, Uy, Uz, Density>, History> levels) {
    return {derivative, levels};
}

namespace detail {

/// @brief Interpolates a 3D cell velocity vector across an interior face using owner weight `w_o`.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Ux Readable rank-one x-velocity view.
/// @tparam Uy Readable rank-one y-velocity view.
/// @tparam Uz Readable rank-one z-velocity view.
/// @param u_x Cell x-velocity view.
/// @param u_y Cell y-velocity view.
/// @param u_z Cell z-velocity view.
/// @param o Local owner cell index.
/// @param n Local neighbour cell index (owned or MPI ghost).
/// @param w_o Geometric owner interpolation weight in `[0, 1]`.
/// @return Interpolated face velocity vector `w_o * u_o + (1 - w_o) * u_n`.
template<class Real, class Ux, class Uy, class Uz>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> interpolate_velocity(
    const Ux& u_x, const Uy& u_y, const Uz& u_z,
    std::size_t o, std::size_t n, Real w_o) {
    const Real w_n = Real{1} - w_o;
    const math::Vector3<Real> u_o{static_cast<Real>(u_x(o)), static_cast<Real>(u_y(o)), static_cast<Real>(u_z(o))};
    const math::Vector3<Real> u_n{static_cast<Real>(u_x(n)), static_cast<Real>(u_y(n)), static_cast<Real>(u_z(n))};
    return u_o * w_o + u_n * w_n;
}

/// @brief Validates optional Rhie-Chow relaxation lag inputs on the host.
/// @tparam Exec Kokkos execution space that will read the lagged views.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Relaxation `NoRelaxationLag` or an instantiation of `RelaxationLag`.
/// @param mesh Primary compute mesh defining `n_inner_faces` and `n_cells`.
/// @param relaxation Relaxation lag policy to validate.
template<class Exec, class Real, class Relaxation>
void validate_relaxation_lag(mesh::device::MeshView<typename Exec::memory_space> mesh,
                             const Relaxation& relaxation) {
    if constexpr (!std::is_same_v<std::remove_cvref_t<Relaxation>, NoRelaxationLag>) {
        const Real alpha = static_cast<Real>(relaxation.alpha_u);
        mpi::require(std::isfinite(alpha) && alpha > Real{0} && alpha <= Real{1},
                     "Incompressible Rhie-Chow: relaxation alpha_u must be finite and in (0, 1]");
        if (alpha == Real{1}) return;
        const auto inner = static_cast<std::size_t>(mesh.sizes.n_inner_faces);
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        scalar::detail::validate_view<Exec>(relaxation.mass_flux, inner);
        scalar::detail::validate_view<Exec>(relaxation.u_x, cells);
        scalar::detail::validate_view<Exec>(relaxation.u_y, cells);
        scalar::detail::validate_view<Exec>(relaxation.u_z, cells);
    }
}

/// @brief Validates optional Rhie-Chow transient history lag inputs on the host.
/// @tparam Exec Kokkos execution space that will read the lagged history views.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Transient `NoTransientLag` or an instantiation of `TransientLag`.
/// @param mesh Primary compute mesh defining `n_inner_faces` and `n_cells`.
/// @param transient Transient lag policy to validate.
template<class Exec, class Real, class Transient>
void validate_transient_lag(mesh::device::MeshView<typename Exec::memory_space> mesh,
                            const Transient& transient) {
    if constexpr (!std::is_same_v<std::remove_cvref_t<Transient>, NoTransientLag>) {
        const auto& weights = transient.derivative.weights;
        mpi::require(std::isfinite(static_cast<Real>(weights[0])) && static_cast<Real>(weights[0]) > Real{0},
                     "Incompressible Rhie-Chow: current time-derivative weight must be finite and positive");
        const auto inner = static_cast<std::size_t>(mesh.sizes.n_inner_faces);
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        for (std::size_t j = 0; j < transient.levels.size(); ++j) {
            mpi::require(std::isfinite(static_cast<Real>(weights[j + 1])),
                         "Incompressible Rhie-Chow: history time-derivative weight must be finite");
            const auto& level = transient.levels[j];
            scalar::detail::validate_view<Exec>(level.mass_flux, inner);
            scalar::detail::validate_view<Exec>(level.u_x, cells);
            scalar::detail::validate_view<Exec>(level.u_y, cells);
            scalar::detail::validate_view<Exec>(level.u_z, cells);
            validate_face_coefficient<Exec>(mesh, level.density);
        }
    }
}

/// @brief Computes consistent Choi/Majumdar Rhie-Chow face mass fluxes on interior and MPI-interface faces.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type for interpolation and pressure-difference terms.
/// @tparam MassFluxOut Writable rank-one face mass flow rate view (`extent >= n_faces`).
/// @tparam Ux Readable rank-one cell x-velocity view (`extent >= n_cells`).
/// @tparam Uy Readable rank-one cell y-velocity view (`extent >= n_cells`).
/// @tparam Uz Readable rank-one cell z-velocity view (`extent >= n_cells`).
/// @tparam Pressure Readable rank-one cell pressure view (`extent >= n_cells`).
/// @tparam GradP Device-callable cell pressure-gradient reader covering `n_cells`.
/// @tparam DView Readable rank-one `d_P = V_P / a_P_eff` view (`extent >= n_cells`).
/// @tparam Density Device-callable returning positive face density `rho_f` for an interior face context.
/// @tparam Relaxation `NoRelaxationLag` or `RelaxationLag`.
/// @tparam Transient `NoTransientLag` or `TransientLag`.
/// @tparam ScalarFlags Writable device flags containing `transport::scalar::DiagnosticGroup`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class MassFluxOut, class Ux, class Uy, class Uz,
         class Pressure, class GradP, class DView, class Density,
         class Relaxation, class Transient, class ScalarFlags, class Flags>
struct RhieChowInnerKernel {
    scalar::diffusion::StencilData<Space> stencil; ///< Borrowed mesh geometry and optional cached metrics.
    LocalIndex n_own;                              ///< Number of owned cells on this rank.
    LocalIndex n_cells;                            ///< Number of real cells (owned plus MPI ghosts).
    MassFluxOut mass_flux_out;                     ///< Output signed face mass flow rate `m_f^*`.
    Ux u_x;                                        ///< Predictor x-velocity `u^*`.
    Uy u_y;                                        ///< Predictor y-velocity `v^*`.
    Uz u_z;                                        ///< Predictor z-velocity `w^*`.
    Pressure pressure;                             ///< Cell pressure `p`.
    GradP grad_p;                                  ///< Cell pressure gradient `grad(p)` with current ghosts.
    DView d_p;                                     ///< Momentum coefficient ratio `d_P = V_P / a_P_eff`.
    Density density;                               ///< Positive face density provider `rho_f`.
    Relaxation relaxation;                         ///< Optional under-relaxation lag term.
    Transient transient;                           ///< Optional transient history lag term.
    ScalarFlags scalar_flags;                      ///< Scalar diffusion diagnostics passed to `interior_flux`.
    Flags flags;                                   ///< Incompressible diagnostics for the open assembly batch.
    Real time;                                     ///< Physical evaluation time passed to face providers.

    /// @brief Evaluates the owner-outward Rhie-Chow mass flow rate for one interior or interface face.
    /// @param face Local index in `[0, n_inner_faces)`.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto metrics = stencil.template interior<Real, true>(face, time);
        const auto& c = metrics.context;
        if (c.owner < 0 || c.owner >= n_own || c.neighbour < 0 || c.neighbour >= n_cells ||
            !Kokkos::isfinite(c.distance) || !(c.distance > Real{0}) ||
            !Kokkos::isfinite(c.area) || c.area < Real{0} ||
            !Kokkos::isfinite(c.owner_weight) || !(c.owner_weight >= Real{0} && c.owner_weight <= Real{1})) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const std::size_t f = static_cast<std::size_t>(face);
        const std::size_t o = static_cast<std::size_t>(c.owner);
        const std::size_t nb = static_cast<std::size_t>(c.neighbour);
        const Real w_o = c.owner_weight;
        const Real w_n = Real{1} - w_o;

        const Real rho_f = static_cast<Real>(density(c));
        const Real d_o = static_cast<Real>(d_p(o));
        const Real d_n = static_cast<Real>(d_p(nb));
        if (!Kokkos::isfinite(rho_f) || !(rho_f > Real{0}) ||
            !Kokkos::isfinite(d_o) || !(d_o > Real{0}) ||
            !Kokkos::isfinite(d_n) || !(d_n > Real{0})) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }

        const auto u_bar = interpolate_velocity<Real>(u_x, u_y, u_z, o, nb, w_o);
        const Real p_o = static_cast<Real>(pressure(o));
        const Real p_n = static_cast<Real>(pressure(nb));
        const auto gp_o = grad_p(o);
        const auto gp_n = grad_p(nb);
        const math::Vector3<Real> grad_p_bar{
            w_o * static_cast<Real>(gp_o[0]) + w_n * static_cast<Real>(gp_n[0]),
            w_o * static_cast<Real>(gp_o[1]) + w_n * static_cast<Real>(gp_n[1]),
            w_o * static_cast<Real>(gp_o[2]) + w_n * static_cast<Real>(gp_n[2])};
        if (!math::isfinite(u_bar) || !Kokkos::isfinite(p_o) || !Kokkos::isfinite(p_n) || !math::isfinite(grad_p_bar)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }

        const transport::InterpolatedCellCoefficient<DView, transport::ArithmeticCoefficient> d_interp{d_p, {}};
        const auto d_law = transport::IsotropicDiffusion{d_interp};
        const Real d_bar = static_cast<Real>(d_interp(c));
        const auto flux = scalar::diffusion::interior_flux<Real>(
            stencil, face, d_law, numerics::gradient::GradientCorrection{grad_p}, scalar_flags, time);
        if (!(flux.conductance > Real{0})) return;

        const math::Vector3<Real> normal{c.nx, c.ny, c.nz};
        // Combine compact two-point and nonorthogonal pressure terms with cell-gradient cancellation.
        const Real pressure_term =
            flux.conductance * (p_o - p_n) + flux.constant + d_bar * c.area * normal.dot(grad_p_bar);
        Real m_f = rho_f * (c.area * u_bar.dot(normal) + pressure_term);

        if constexpr (!std::is_same_v<std::remove_cvref_t<Relaxation>, NoRelaxationLag>) {
            const Real alpha = static_cast<Real>(relaxation.alpha_u);
            if (alpha < Real{1}) {
                const Real m_prev = static_cast<Real>(relaxation.mass_flux(f));
                const auto u_prev = interpolate_velocity<Real>(
                    relaxation.u_x, relaxation.u_y, relaxation.u_z, o, nb, w_o);
                if (!Kokkos::isfinite(m_prev) || !math::isfinite(u_prev)) {
                    flags.set(AssemblyFlag::BadSystem);
                    return;
                }
                m_f += (Real{1} - alpha) * (m_prev - rho_f * c.area * u_prev.dot(normal));
            }
        }

        if constexpr (!std::is_same_v<std::remove_cvref_t<Transient>, NoTransientLag>) {
            Real history_sum = Real{0};
            for (std::size_t j = 0; j < transient.levels.size(); ++j) {
                const Real w_j = static_cast<Real>(transient.derivative.weights[j + 1]);
                const auto& level = transient.levels[j];
                const Real rho_j = static_cast<Real>(level.density(c));
                const Real m_j = static_cast<Real>(level.mass_flux(f));
                const auto u_j = interpolate_velocity<Real>(level.u_x, level.u_y, level.u_z, o, nb, w_o);
                if (!Kokkos::isfinite(rho_j) || !(rho_j > Real{0}) ||
                    !Kokkos::isfinite(m_j) || !math::isfinite(u_j)) {
                    flags.set(AssemblyFlag::BadSystem);
                    return;
                }
                history_sum += (-w_j) * (m_j - rho_j * c.area * u_j.dot(normal));
            }
            m_f += rho_f * d_bar * history_sum;
        }

        store_checked(mass_flux_out, f, m_f, flags);
    }
};

/// @brief Computes boundary face mass fluxes for one physical patch, using Rhie-Chow at `PressureOutlet` outflow.
/// @tparam Space Memory space of the borrowed mesh geometry views.
/// @tparam Real Floating-point arithmetic type.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical boundary condition stored on the active patch.
/// @tparam MassFluxOut Writable rank-one face mass flow rate view (`extent >= n_faces`).
/// @tparam Ux Readable rank-one cell x-velocity view (`extent >= n_own`).
/// @tparam Uy Readable rank-one cell y-velocity view (`extent >= n_own`).
/// @tparam Uz Readable rank-one cell z-velocity view (`extent >= n_own`).
/// @tparam Pressure Readable rank-one cell pressure view (`extent >= n_own`).
/// @tparam GradP Device-callable cell pressure-gradient reader covering `n_own`.
/// @tparam DView Readable rank-one `d_P = V_P / a_P_eff` view (`extent >= n_own`).
/// @tparam Density Device-callable returning positive face density `rho_f` for a `boundary::FaceContext<Real>`.
/// @tparam Correction Device-callable returning explicit tangential velocity increment at `PressureOutlet`.
/// @tparam ScalarFlags Writable device flags containing `transport::scalar::DiagnosticGroup`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class CondReal, class Condition,
         class MassFluxOut, class Ux, class Uy, class Uz,
         class Pressure, class GradP, class DView, class Density,
         class Correction, class ScalarFlags, class Flags>
struct RhieChowBoundaryKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh geometry used to build boundary contexts.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    Condition condition;                    ///< Physical boundary condition assigned to the active patch.
    MassFluxOut mass_flux_out;              ///< Output signed face mass flow rate `m_f^*`.
    Ux u_x;                                 ///< Predictor x-velocity.
    Uy u_y;                                 ///< Predictor y-velocity.
    Uz u_z;                                 ///< Predictor z-velocity.
    Pressure pressure;                      ///< Cell pressure `p`.
    GradP grad_p;                           ///< Cell pressure gradient `grad(p)`.
    DView d_p;                              ///< Momentum coefficient ratio `d_P = V_P / a_P_eff`.
    Density density;                        ///< Positive face density provider `rho_f`.
    Correction velocity_correction;         ///< Optional explicit tangential velocity increment at outlets.
    ScalarFlags scalar_flags;               ///< Scalar diffusion diagnostics passed to `boundary_flux`.
    Flags flags;                            ///< Incompressible diagnostics for the open assembly batch.
    Real time;                              ///< Physical evaluation time passed to profile providers.

    /// @brief Evaluates the outward face mass flow rate on one boundary face.
    /// @param face Local index of a face on the active boundary patch.
    /// @details At `PressureOutlet`, checks the backflow policy both when the owner velocity points inward
    /// and when the Rhie-Chow pressure correction reverses an outward owner velocity to a negative mass rate.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if constexpr (!is_incompressible_condition<Numeric, CondReal>) {
            flags.set(AssemblyFlag::BadBoundary);
        } else {
            if (c.owner < 0 || c.owner >= n_own ||
                !Kokkos::isfinite(c.distance) || !(c.distance > Real{0}) ||
                !Kokkos::isfinite(c.area) || c.area < Real{0}) {
                flags.set(AssemblyFlag::BadBoundary);
                return;
            }
            const Real rho_f = static_cast<Real>(density(c));
            if (!Kokkos::isfinite(rho_f) || !(rho_f > Real{0})) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const std::size_t f = static_cast<std::size_t>(face);
            const auto normal = boundary::physical::normal(c);

            if constexpr (is_no_slip_wall<Numeric, CondReal> ||
                          std::is_same_v<Numeric, boundary::physical::VelocityInlet<CondReal>>) {
                const auto u_face = math::cast<Real>(numeric.velocity);
                if (!math::isfinite(u_face)) {
                    flags.set(AssemblyFlag::BadBoundary);
                    return;
                }
                store_checked(mass_flux_out, f, rho_f * c.area * u_face.dot(normal), flags);
            } else if constexpr (std::is_same_v<Numeric, boundary::physical::SlipWall<CondReal>>) {
                const auto u_wall = math::cast<Real>(numeric.velocity);
                if (!math::isfinite(u_wall)) {
                    flags.set(AssemblyFlag::BadBoundary);
                    return;
                }
                store_checked(mass_flux_out, f, rho_f * c.area * u_wall.dot(normal), flags);
            } else if constexpr (std::is_same_v<Numeric, boundary::physical::Symmetry>) {
                store_checked(mass_flux_out, f, Real{0}, flags);
            } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<CondReal>>) {
                const std::size_t o = static_cast<std::size_t>(c.owner);
                const Real d_o = static_cast<Real>(d_p(o));
                const Real p_o = static_cast<Real>(pressure(o));
                const Real p_out = static_cast<Real>(numeric.pressure);
                const math::Vector3<Real> u_o{
                    static_cast<Real>(u_x(o)), static_cast<Real>(u_y(o)), static_cast<Real>(u_z(o))};
                const auto gp_o = grad_p(o);
                const math::Vector3<Real> grad_p_o{
                    static_cast<Real>(gp_o[0]), static_cast<Real>(gp_o[1]), static_cast<Real>(gp_o[2])};
                const auto delta = math::cast<Real>(velocity_correction(c));
                if (!Kokkos::isfinite(d_o) || !(d_o > Real{0}) ||
                    !Kokkos::isfinite(p_o) || !Kokkos::isfinite(p_out) ||
                    !math::isfinite(u_o) || !math::isfinite(grad_p_o)) {
                    flags.set(AssemblyFlag::BadSystem);
                    return;
                }
                if (!math::isfinite(delta)) {
                    flags.set(AssemblyFlag::BadCorrection);
                    return;
                }
                const Real u_n = (u_o + delta).dot(normal);
                if (u_n < Real{0}) {
                    math::Vector3<Real> backflow_velocity{};
                    if (!try_outlet_backflow_velocity(condition, c, u_n, backflow_velocity)) {
                        flags.set(AssemblyFlag::BadBackflow);
                        return;
                    }
                    store_checked(mass_flux_out, f, rho_f * c.area * backflow_velocity.dot(normal), flags);
                    return;
                }
                const Real pressure_jump = p_out - p_o;
                const auto fixed_p = boundary::scalar::FixedValue<Real>{pressure_jump};
                const auto d_law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{d_o}};
                const auto flux = scalar::diffusion::boundary_flux(
                    c, fixed_p, d_law, numerics::gradient::GradientCorrection{grad_p}, scalar_flags);
                // Shift pressures by p_o so the owner term vanishes and roundoff scaling stays gauge-invariant.
                const Real rc_term = flux.constant + d_o * c.area * normal.dot(grad_p_o);
                Real m_out = rho_f * (c.area * u_n + rc_term);
                if (!Kokkos::isfinite(m_out)) {
                    flags.set(AssemblyFlag::BadSystem);
                    return;
                }
                const Real u_mag = Kokkos::abs(u_o.x) + Kokkos::abs(u_o.y) + Kokkos::abs(u_o.z) +
                                   Kokkos::abs(delta.x) + Kokkos::abs(delta.y) + Kokkos::abs(delta.z);
                const Real gp_mag = Kokkos::abs(grad_p_o.x) + Kokkos::abs(grad_p_o.y) + Kokkos::abs(grad_p_o.z);
                const Real t_mag = Kokkos::abs(c.tx) + Kokkos::abs(c.ty) + Kokkos::abs(c.tz);
                const Real scale = rho_f * (c.area * u_mag +
                                            flux.owner * (Kokkos::abs(pressure_jump) + gp_mag * t_mag) +
                                            Kokkos::abs(flux.constant) +
                                            d_o * c.area * gp_mag);
                const Real eps = Kokkos::max(Kokkos::epsilon_v<Real>,
                                             static_cast<Real>(Kokkos::epsilon_v<GeometryReal>));
                const Real roundoff = Real{64} * eps * scale;
                // Zero out pure cancellation noise so linear pressure at u_n = 0 does not trigger false backflow.
                if (Kokkos::isfinite(roundoff) && Kokkos::abs(m_out) <= roundoff) {
                    m_out = Real{0};
                } else if (m_out < Real{0}) {
                    // Pressure correction reversed an outward velocity; validate the computed flux against backflow policy.
                    const Real u_n_out = normal_speed_from_mass_rate(m_out, rho_f, c.area);
                    math::Vector3<Real> backflow_velocity{};
                    if (!try_outlet_backflow_velocity(condition, c, u_n_out, backflow_velocity)) {
                        flags.set(AssemblyFlag::BadBackflow);
                        return;
                    }
                }
                store_checked(mass_flux_out, f, m_out, flags);
            }
        }
    }
};

} // namespace detail

/// @brief Computes consistent Choi/Majumdar Rhie-Chow face mass flow rates on all local faces.
/// @tparam Real Floating-point arithmetic type used for interpolation, pressure, and flux math.
/// @tparam Space Kokkos memory space of the borrowed mesh and optional metric cache.
/// @tparam Boundary Instantiation of `boundary::physical::Manager` matching `mesh`.
/// @tparam MassFluxOut Writable rank-one view receiving signed face mass flow rates (`extent >= n_faces`).
/// @tparam Ux Readable rank-one cell x-velocity view (`extent >= n_cells`).
/// @tparam Uy Readable rank-one cell y-velocity view (`extent >= n_cells`).
/// @tparam Uz Readable rank-one cell z-velocity view (`extent >= n_cells`).
/// @tparam Pressure Readable rank-one cell pressure view (`extent >= n_cells`).
/// @tparam GradP Device-callable cell pressure-gradient reader covering `n_cells`.
/// @tparam DView Readable rank-one `d_P = V_P / a_P_eff` view (`extent >= n_cells`).
/// @tparam Density Device-callable returning positive face density `rho_f` on interior and boundary contexts.
/// @tparam Status Diagnostic status registering both `transport::scalar::DiagnosticGroup` and
///                `transport::incompressible::DiagnosticGroup`.
/// @tparam Relaxation `NoRelaxationLag` (default) or `RelaxationLag` for under-relaxation consistency.
/// @tparam Transient `NoTransientLag` (default) or `TransientLag` for transient time-step consistency.
/// @tparam VelocityCorrection Device-callable returning tangential velocity increment at `PressureOutlet`
///                            (defaults to `boundary::physical::ZeroVelocityIncrement`).
/// @param mesh Borrowed device mesh with `faces_grouped == true`, `FaceCells`, `CellGeometry`, and `FaceGeometry`.
/// @param aux_geometry Optional cached diffusion metrics (`{}` computes weights and vectors on demand).
/// @param boundary Finalized physical boundary manager borrowing the same compute mesh.
/// @param mass_flux_out Output signed face mass flow rates (`m_f^*`, positive owner-to-neighbour / outward).
/// @param u_x Predictor cell x-velocity with current MPI ghosts.
/// @param u_y Predictor cell y-velocity with current MPI ghosts.
/// @param u_z Predictor cell z-velocity with current MPI ghosts.
/// @param pressure Cell pressure with current MPI ghosts.
/// @param grad_p Cell pressure-gradient reader with current MPI ghosts.
/// @param d_p Momentum coefficient ratio `d_P = V_P / a_P_eff` with current MPI ghosts.
/// @param density Positive face density provider accepting both interior and boundary face contexts.
/// @param status Open diagnostic batch registering scalar and incompressible diagnostic groups.
/// @param time Physical evaluation time passed to face and boundary providers.
/// @param relaxation Optional under-relaxation lag term (skipped at compile time with `NoRelaxationLag`).
/// @param transient Optional transient history lag term (skipped at compile time with `NoTransientLag`).
/// @param velocity_correction Explicit tangential velocity increment used at `PressureOutlet` faces.
/// @details Reuses `scalar::diffusion::interior_flux` and `scalar::diffusion::boundary_flux` with arithmetic
/// face interpolation of `d_P` so linear pressure fields cancel identically on orthogonal and nonorthogonal
/// meshes. Note: calling `boundary_flux` on `PressureOutlet` sets `scalar::detail::HasAnchor`; open a fresh
/// diagnostic batch before assembling the pressure-correction Poisson system so `has_local_diffusion_anchor()`
/// reflects only the Poisson boundary conditions. Keep all borrowed inputs disjoint from `mass_flux_out` and
/// alive until the queued kernels complete.
template<class Real = ComputeReal, class Space, class Boundary,
         class MassFluxOut, class Ux, class Uy, class Uz,
         class Pressure, class GradP, class DView, class Density, class Status,
         class Relaxation = NoRelaxationLag, class Transient = NoTransientLag,
         class VelocityCorrection = boundary::physical::ZeroVelocityIncrement>
void compute_rhie_chow_mass_flux_async(mesh::device::MeshView<Space> mesh,
                                       mesh::device::AuxGeometryView<Space> aux_geometry,
                                       const Boundary& boundary,
                                       MassFluxOut mass_flux_out,
                                       Ux u_x, Uy u_y, Uz u_z,
                                       Pressure pressure, GradP grad_p, DView d_p,
                                       Density density, Status& status,
                                       std::type_identity_t<Real> time = Real{0},
                                       Relaxation relaxation = {},
                                       Transient transient = {},
                                       VelocityCorrection velocity_correction = {}) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using ScalarFlags = diagnostics::DeviceFlags<scalar::DiagnosticGroup>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(std::is_floating_point_v<Real>);
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible Rhie-Chow: mesh memory space is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(std::isfinite(time), "Incompressible Rhie-Chow: time must be finite");
        detail::validate_face_mesh(mesh, "Incompressible Rhie-Chow");
        detail::validate_boundary_mesh(mesh, boundary, "Incompressible Rhie-Chow");

        const auto faces = static_cast<std::size_t>(mesh.sizes.n_faces);
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
        scalar::detail::validate_output<Exec>(mass_flux_out, faces);
        scalar::detail::validate_view<Exec>(u_x, cells);
        scalar::detail::validate_view<Exec>(u_y, cells);
        scalar::detail::validate_view<Exec>(u_z, cells);
        scalar::detail::validate_view<Exec>(pressure, cells);
        scalar::detail::validate_view<Exec>(d_p, cells);
        detail::validate_gradients<Exec>(grad_p, cells);
        detail::validate_face_coefficient<Exec>(mesh, density);
        detail::validate_relaxation_lag<Exec, Real>(mesh, relaxation);
        detail::validate_transient_lag<Exec, Real>(mesh, transient);
        if constexpr (requires { velocity_correction.template validate<Exec>(owned); })
            mpi::guarded([&] { velocity_correction.template validate<Exec>(owned); });

        const auto& exec = status.execution_space_instance();
        mpi::require(boundary.execution_space() == exec,
                     "Incompressible Rhie-Chow: boundary execution instance mismatch");
        if (mesh.sizes.n_faces == 0) return;

        const auto scalar_flags = status.template device_flags<scalar::DiagnosticGroup>(exec);
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        const scalar::diffusion::StencilData<Space> stencil(mesh, {}, aux_geometry);
        if (mesh.sizes.n_inner_faces > 0) {
            Kokkos::parallel_for("incompressible/rhie_chow_inner",
                Range(exec, 0, mesh.sizes.n_inner_faces),
                detail::RhieChowInnerKernel<Space, Real, MassFluxOut, Ux, Uy, Uz, Pressure, GradP,
                                            DView, Density, Relaxation, Transient, ScalarFlags, Flags>{
                    stencil, mesh.sizes.n_own, mesh.sizes.n_cells, mass_flux_out,
                    u_x, u_y, u_z, pressure, grad_p, d_p, density, relaxation, transient,
                    scalar_flags, flags, time});
        }
        boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            using CondReal = detail::boundary_real_t<std::remove_cvref_t<Boundary>>;
            Kokkos::parallel_for("incompressible/rhie_chow_boundary",
                Range(exec, range.begin, range.end),
                detail::RhieChowBoundaryKernel<Space, Real, CondReal, C, MassFluxOut, Ux, Uy, Uz,
                                               Pressure, GradP, DView, Density, VelocityCorrection,
                                               ScalarFlags, Flags>{
                    boundary.geometry_view(), mesh.sizes.n_own, condition, mass_flux_out,
                    u_x, u_y, u_z, pressure, grad_p, d_p, density, velocity_correction,
                    scalar_flags, flags, time});
        });
    });
}

} // namespace krona::transport::incompressible
