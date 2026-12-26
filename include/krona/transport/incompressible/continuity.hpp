#pragma once

#include <krona/boundary/patches.hpp>
#include <krona/boundary/profiles.hpp>
#include <krona/boundary/scalar/conditions.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/math/vector3.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/scalar/detail/views.hpp>
#include <krona/transport/scalar/diffusion/face_flux.hpp>
#include <krona/transport/scalar/diffusion/stencil_data.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Zero-overhead default provider for `d(rho)/dt = 0` in constant-density continuity equations.
struct NoMassTimeDerivative {};

/// @brief Face diffusivity provider evaluating `rho_f * d_bar_f` with arithmetic interpolation of `d_P`.
/// @tparam Density Device-callable returning positive face density `rho_f` on interior and boundary contexts.
/// @tparam DView Readable rank-one view holding `d_P = V_P / a_P_eff` (owned plus MPI ghosts).
/// @details Share this provider between the pressure-correction `DiffusionOperator` and
/// `correct_face_fluxes_async()` so discrete continuity holds exactly after flux correction.
template<class Density, class DView>
struct PressureDiffusivity {
    Density density;                                                                   ///< Positive face density provider `rho_f`.
    transport::InterpolatedCellCoefficient<DView, transport::ArithmeticCoefficient> d; ///< Arithmetic interpolator for `d_P`.

    /// @brief Evaluates `rho_f * d_bar_f` at an interior or boundary face context.
    /// @tparam Context `scalar::diffusion::InteriorFaceContext` or `boundary::FaceContext`.
    /// @param c Face context carrying owner, optional neighbour/weight, and evaluation time.
    /// @return Positive diffusivity `rho_f * d_bar_f`, or the first invalid input so diffusion flags it.
    template<class Context>
    KOKKOS_INLINE_FUNCTION auto operator()(const Context& c) const {
        const auto rho = density(c);
        const auto d_face = d(c);
        using Real = std::common_type_t<decltype(rho), decltype(d_face)>;
        const Real r = static_cast<Real>(rho);
        const Real df = static_cast<Real>(d_face);
        if (!Kokkos::isfinite(r) || !(r > Real{0})) return r;
        if (!Kokkos::isfinite(df) || !(df > Real{0})) return df;
        return r * df;
    }
};

/// @brief Builds a `PressureDiffusivity` combining face density with arithmetically interpolated `d_P`.
/// @tparam Density Device-callable returning positive face density `rho_f`.
/// @tparam DView Readable rank-one view holding `d_P = V_P / a_P_eff` (owned plus MPI ghosts).
/// @param density Positive face density provider.
/// @param d_p Cell `d_P` view covering owned and MPI ghost cells.
/// @return `PressureDiffusivity<Density, DView>` matching Rhie-Chow's `rho_f * d_bar_f`.
template<class Density, class DView>
[[nodiscard]] PressureDiffusivity<Density, DView> pressure_diffusivity(Density density, DView d_p) {
    return {density, {d_p, {}}};
}

/// @brief Tolerances and failure policy for the global pure-Neumann RHS compatibility check.
/// @details Compatibility requires `|sum(rhs)| <= absolute_tolerance + relative_tolerance * scale`.
/// If `rhs` or `mass_flux` uses narrower storage than `AccumulationReal` (such as `StorageReal` in `MIXED`),
/// size `relative_tolerance` to match that narrower storage precision.
struct CompatibilityOptions {
    AccumulationReal relative_tolerance =
        std::max(static_cast<AccumulationReal>(1.0e-10),
                 static_cast<AccumulationReal>(1024) * std::numeric_limits<AccumulationReal>::epsilon()); ///< Relative tolerance against `scale`.
    AccumulationReal absolute_tolerance = AccumulationReal{0};                                            ///< Absolute tolerance on global imbalance.
    bool fail_on_incompatible = true;                                                                     ///< Abort cleanly via `mpi::fatal` when incompatible.
};

/// @brief Result of the global pure-Neumann anchor and compatibility check performed before pinning.
struct CompatibilityReport {
    bool anchored = false;              ///< True when at least one rank has a diffusive boundary anchor.
    bool compatible = true;             ///< True when anchored or global imbalance satisfies the tolerance.
    AccumulationReal imbalance = 0;     ///< Global sum of `rhs` across all owned cells (zero when anchored).
    AccumulationReal scale = 0;         ///< Global reference magnitude used in the relative check (zero when anchored).
    AccumulationReal boundary_flux = 0; ///< Global net outward boundary mass flux when `mass_flux` is supplied.
};

namespace detail {

/// @brief Validates a `PressureDiffusivity` provider's storage (no-op for other coefficient types).
/// @tparam Exec Kokkos execution space that will read the coefficient views.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam Diffusivity Coefficient provider type.
/// @param mesh Borrowed compute mesh view.
/// @param diffusivity Coefficient provider to validate.
template<class Exec, class Space, class Diffusivity>
void validate_diffusivity_provider(mesh::device::MeshView<Space> mesh, const Diffusivity& diffusivity) {
    if constexpr (requires { diffusivity.density; diffusivity.d.values; }) {
        validate_face_coefficient<Exec>(mesh, diffusivity.density);
        scalar::detail::validate_view<Exec>(diffusivity.d.values, static_cast<std::size_t>(mesh.sizes.n_cells));
    } else {
        validate_face_coefficient<Exec>(mesh, diffusivity);
    }
}

/// @brief Gathers `-sum(m_f^*) - V_P * d(rho)/dt` into the continuity RHS for one owned cell.
/// @tparam Space Memory space of the borrowed mesh and adjacency views.
/// @tparam Real Floating-point type used to evaluate the volumetric mass time derivative.
/// @tparam RhsView Writable rank-one owned-cell RHS view.
/// @tparam FluxView Readable rank-one face mass flow rate view (`extent >= n_faces`).
/// @tparam MassTimeDerivative `NoMassTimeDerivative` or cell-callable `d_rho_dt(std::size_t cell)`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class RhsView, class FluxView, class MassTimeDerivative, class Flags>
struct ContinuitySourceKernel {
    mesh::device::MeshView<Space> mesh;             ///< Primary mesh connectivity and cell volumes.
    mesh::device::AuxConnectivityView<Space> conn;  ///< Cell-to-face incidence rows for owned cells.
    RhsView rhs;                                    ///< Initialized owned-cell pressure-correction RHS.
    FluxView mass_flux;                             ///< Signed face mass flow rates `m_f^*`.
    MassTimeDerivative mass_time_derivative;        ///< Optional `d(rho)/dt` cell provider.
    Flags flags;                                    ///< Diagnostics for the open assembly batch.

    /// @brief Adds the negative net outward face mass flux (and optional `-V_P * d(rho)/dt`) for `cell`.
    /// @param cell Local index of an owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        using SumReal = std::common_type_t<Real, AccumulationReal,
            typename FluxView::non_const_value_type, typename RhsView::non_const_value_type>;
        const std::size_t i = static_cast<std::size_t>(cell);
        SumReal divergence = SumReal{0};

        for (auto k = conn.cell_faces_offsets(i); k < conn.cell_faces_offsets(i + 1); ++k) {
            const LocalIndex face = conn.cell_faces(k);
            if (face < 0 || face >= mesh.sizes.n_faces) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const std::size_t f = static_cast<std::size_t>(face);
            const LocalIndex owner = mesh.connectivity.face_owner(f);
            const bool on_owner = owner == cell;
            if (!on_owner && (face >= mesh.sizes.n_inner_faces || mesh.connectivity.face_neigh(f) != cell)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            const SumReal m_f = static_cast<SumReal>(mass_flux(f));
            if (!Kokkos::isfinite(m_f)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            divergence += on_owner ? m_f : -m_f;
        }

        SumReal contribution = -divergence;
        if constexpr (!std::is_same_v<std::remove_cvref_t<MassTimeDerivative>, NoMassTimeDerivative>) {
            const Real volume = static_cast<Real>(mesh.geometry.cell_volume(i));
            const Real drho_dt = static_cast<Real>(mass_time_derivative(i));
            if (!Kokkos::isfinite(volume) || !(volume > Real{0}) || !Kokkos::isfinite(drho_dt)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            contribution -= static_cast<SumReal>(volume) * static_cast<SumReal>(drho_dt);
        }
        add_checked(rhs, i, contribution, flags);
    }
};

/// @brief Reduction accumulator for global RHS sum and magnitude sum.
struct SumPair {
    AccumulationReal signed_sum = 0; ///< Sum of signed values.
    AccumulationReal abs_sum = 0;    ///< Sum of absolute values.

    /// @brief Combines two partial reduction pairs.
    /// @param other Partial pair to accumulate into `*this`.
    KOKKOS_INLINE_FUNCTION void operator+=(const SumPair& other) noexcept {
        signed_sum += other.signed_sum;
        abs_sum += other.abs_sum;
    }
};

/// @brief Reduces `sum(view(i))` and `sum(|view(i)|)` over `[begin, end)` on device.
/// @tparam View Readable rank-one floating-point view.
template<class View>
struct SignedAndAbsSum {
    View view; ///< Source array read over `[begin, end)`.

    /// @brief Accumulates `view(i)` and `|view(i)|` into `acc`.
    /// @param i Local index within the reduced range.
    /// @param acc Running partial pair of signed and absolute sums.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex i, SumPair& acc) const {
        const AccumulationReal v = static_cast<AccumulationReal>(view(static_cast<std::size_t>(i)));
        acc.signed_sum += v;
        acc.abs_sum += Kokkos::abs(v);
    }
};

/// @brief Applies the discrete Poisson flux correction on interior and MPI-interface faces.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type matching the Poisson solve.
/// @tparam FluxStarView Readable rank-one predicted face mass flow rate view (`m_f^*`).
/// @tparam FluxOutView Writable rank-one corrected face mass flow rate view (may alias `FluxStarView`).
/// @tparam PressureCorrView Readable rank-one solved pressure correction view `p'^{(k+1)}` (`extent >= n_cells`).
/// @tparam Diffusivity Coefficient provider matching the Poisson `DiffusionOperator`.
/// @tparam Correction Gradient correction policy holding the frozen `grad(p')^{(k)}` from the last RHS assembly.
/// @tparam ScalarFlags Writable device flags containing `transport::scalar::DiagnosticGroup`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class FluxStarView, class FluxOutView,
         class PressureCorrView, class Diffusivity, class Correction, class ScalarFlags, class Flags>
struct CorrectInnerFluxKernel {
    scalar::diffusion::StencilData<Space> stencil; ///< Borrowed mesh geometry and optional cached metrics.
    LocalIndex n_own;                              ///< Number of owned cells on this rank.
    LocalIndex n_cells;                            ///< Number of real cells (owned plus MPI ghosts).
    FluxStarView mass_flux_star;                   ///< Predicted face mass flow rates `m_f^*`.
    FluxOutView mass_flux_out;                     ///< Corrected face mass flow rates `m_f`.
    PressureCorrView p_prime;                      ///< Solved pressure correction `p'^{(k+1)}` with current ghosts.
    transport::IsotropicDiffusion<Diffusivity> law; ///< Diffusion law matching the Poisson solve.
    Correction correction;                         ///< Frozen gradient correction matching the last Poisson RHS.
    ScalarFlags scalar_flags;                      ///< Scalar diffusion diagnostics passed to `interior_flux`.
    Flags flags;                                   ///< Incompressible diagnostics for the open assembly batch.
    Real time;                                     ///< Physical evaluation time passed to face providers.

    /// @brief Adds `a_f * (p'_O - p'_N) + c_f^{(k)}` to `m_f^*` for one interior or interface face.
    /// @param face Local index in `[0, n_inner_faces)`.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const std::size_t f = static_cast<std::size_t>(face);
        const LocalIndex owner = stencil.face_owner(f);
        const LocalIndex neighbour = stencil.face_neigh(f);
        if (owner < 0 || owner >= n_own || neighbour < 0 || neighbour >= n_cells) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const Real m_star = static_cast<Real>(mass_flux_star(f));
        const Real p_o = static_cast<Real>(p_prime(static_cast<std::size_t>(owner)));
        const Real p_n = static_cast<Real>(p_prime(static_cast<std::size_t>(neighbour)));
        if (!Kokkos::isfinite(m_star) || !Kokkos::isfinite(p_o) || !Kokkos::isfinite(p_n)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const auto flux = scalar::diffusion::interior_flux<Real>(stencil, face, law, correction, scalar_flags, time);
        if (!(flux.conductance > Real{0})) return;
        store_checked(mass_flux_out, f, m_star + flux.conductance * (p_o - p_n) + flux.constant, flags);
    }
};

/// @brief Applies the discrete Poisson flux correction on one boundary patch.
/// @tparam Space Memory space of the borrowed mesh geometry views.
/// @tparam Real Floating-point arithmetic type matching the Poisson solve.
/// @tparam Condition Concrete scalar boundary condition on the active patch.
/// @tparam FluxStarView Readable rank-one predicted face mass flow rate view (`m_f^*`).
/// @tparam FluxOutView Writable rank-one corrected face mass flow rate view (may alias `FluxStarView`).
/// @tparam PressureCorrView Readable rank-one solved pressure correction view `p'^{(k+1)}`.
/// @tparam Diffusivity Coefficient provider matching the Poisson `DiffusionOperator`.
/// @tparam Correction Frozen gradient correction matching the last Poisson RHS.
/// @tparam ScalarFlags Writable device flags containing `transport::scalar::DiagnosticGroup`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class Condition, class FluxStarView, class FluxOutView,
         class PressureCorrView, class Diffusivity, class Correction, class ScalarFlags, class Flags>
struct CorrectBoundaryFluxKernel {
    boundary::GeometryView<Space> geometry;         ///< Borrowed mesh geometry used to build boundary contexts.
    LocalIndex n_own;                               ///< Number of owned cells on this rank.
    Condition condition;                            ///< Scalar boundary condition assigned to the active patch.
    FluxStarView mass_flux_star;                    ///< Predicted face mass flow rates `m_f^*`.
    FluxOutView mass_flux_out;                      ///< Corrected face mass flow rates `m_f`.
    PressureCorrView p_prime;                       ///< Solved pressure correction `p'^{(k+1)}`.
    transport::IsotropicDiffusion<Diffusivity> law; ///< Diffusion law matching the Poisson solve.
    Correction correction;                          ///< Frozen gradient correction matching the last Poisson RHS.
    ScalarFlags scalar_flags;                       ///< Scalar diffusion diagnostics passed to `boundary_flux`.
    Flags flags;                                    ///< Incompressible diagnostics for the open assembly batch.
    Real time;                                      ///< Physical evaluation time passed to face providers.

    /// @brief Adds `a_b * p'_O + c_b^{(k)}` to `m_f^*` (zero on `NormalGradient{0}` patches).
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        if (c.owner < 0 || c.owner >= n_own ||
            !Kokkos::isfinite(c.distance) || !(c.distance > Real{0})) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        const std::size_t f = static_cast<std::size_t>(face);
        const Real m_star = static_cast<Real>(mass_flux_star(f));
        const Real p_o = static_cast<Real>(p_prime(static_cast<std::size_t>(c.owner)));
        if (!Kokkos::isfinite(m_star) || !Kokkos::isfinite(p_o)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        const auto flux = scalar::diffusion::boundary_flux(c, condition, law, correction, scalar_flags);
        store_checked(mass_flux_out, f, m_star + flux.owner * p_o + flux.constant, flags);
    }
};

/// @brief Fills extended boundary slots of a pressure or pressure-correction field from a scalar boundary view.
/// @tparam Space Memory space of the borrowed geometry view.
/// @tparam Real Floating-point arithmetic type matching the boundary view conditions.
/// @tparam Condition Concrete scalar boundary condition on the active patch.
/// @tparam FieldView Writable extended rank-one scalar field view.
/// @tparam Law Flux-to-gradient law (`NoFluxLaw` for Dirichlet/Neumann pressure projections).
/// @tparam Correction Explicit tangential correction policy.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Space, class Real, class Condition, class FieldView, class Law, class Correction, class Flags>
struct FillPressureBoundaryKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh geometry used to build boundary contexts.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    Condition condition;                    ///< Scalar boundary condition assigned to the active patch.
    FieldView field;                        ///< Extended scalar field holding cells, ghosts, and boundary slots.
    Law law;                                ///< Optional flux law for `FixedFlux` conditions.
    Correction correction;                  ///< Explicit tangential correction policy.
    Flags flags;                            ///< Diagnostics for the open assembly batch.
    Real time;                              ///< Physical evaluation time passed to profile providers.

    /// @brief Evaluates the boundary face value and stores it at `c.extended_index`.
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        if (c.owner < 0 || c.owner >= n_own ||
            !Kokkos::isfinite(c.distance) || !(c.distance > Real{0})) {
            flags.set(AssemblyFlag::BadBoundary);
            return;
        }
        Real value = Real{0};
        if constexpr (boundary::scalar::is_fixed_value<std::remove_cvref_t<Condition>>) {
            value = static_cast<Real>(boundary::profile::sample(condition.value, c));
        } else {
            const Real increment = static_cast<Real>(correction(c));
            const auto relation = boundary::scalar::make_relation(condition, c, increment, law);
            if (!Kokkos::isfinite(increment) || !boundary::scalar::finite(relation)) {
                flags.set(AssemblyFlag::BadBoundary);
                return;
            }
            const Real owner = relation.value_owner == Real{0}
                ? Real{0}
                : static_cast<Real>(field(static_cast<std::size_t>(c.owner)));
            if (!Kokkos::isfinite(owner)) {
                flags.set(AssemblyFlag::BadSystem);
                return;
            }
            value = relation.face_value(owner);
        }
        store_checked(field, c.extended_index, value, flags);
    }
};

/// @brief Updates owned cell velocity via `u_P <- u_P^* - d_P * grad(p')_P`.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Ux Writable rank-one x-velocity view.
/// @tparam Uy Writable rank-one y-velocity view.
/// @tparam Uz Writable rank-one z-velocity view.
/// @tparam DView Readable rank-one `d_P = V_P / a_P_eff` view.
/// @tparam GradPPrime Device-callable cell gradient reader for `p'^{(k+1)}`.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Real, class Ux, class Uy, class Uz, class DView, class GradPPrime, class Flags>
struct UpdateVelocityKernel {
    Ux u_x;                  ///< Cell x-velocity updated in place on `[0, n_own)`.
    Uy u_y;                  ///< Cell y-velocity updated in place on `[0, n_own)`.
    Uz u_z;                  ///< Cell z-velocity updated in place on `[0, n_own)`.
    DView d_p;               ///< Momentum coefficient ratio `d_P = V_P / a_P_eff`.
    GradPPrime grad_p_prime; ///< Recomputed cell gradient `grad(p')^{(k+1)}`.
    Flags flags;             ///< Diagnostics for the open assembly batch.

    /// @brief Applies `-d_P * grad(p')_P` to the three velocity components of owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        const Real d = static_cast<Real>(d_p(i));
        const auto g = grad_p_prime(i);
        const math::Vector3<Real> gp{static_cast<Real>(g[0]), static_cast<Real>(g[1]), static_cast<Real>(g[2])};
        if (!Kokkos::isfinite(d) || !(d > Real{0}) || !math::isfinite(gp)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        add_checked(u_x, i, -d * gp.x, flags);
        add_checked(u_y, i, -d * gp.y, flags);
        add_checked(u_z, i, -d * gp.z, flags);
    }
};

/// @brief Updates owned cell pressure via `p_P <- p_P + alpha_p * p'_P`.
/// @tparam Real Floating-point arithmetic type.
/// @tparam PView Writable rank-one cell pressure view.
/// @tparam PPrimeView Readable rank-one cell pressure-correction view.
/// @tparam Flags Writable device flags containing `transport::incompressible::DiagnosticGroup`.
template<class Real, class PView, class PPrimeView, class Flags>
struct UpdatePressureKernel {
    PView pressure;       ///< Cell pressure updated in place on `[0, n_own)`.
    PPrimeView p_prime;   ///< Solved pressure correction `p'^{(k+1)}`.
    Real alpha_p;         ///< Pressure under-relaxation factor in `(0, 1]`.
    Flags flags;          ///< Diagnostics for the open assembly batch.

    /// @brief Adds `alpha_p * p'_P` to owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        const Real corr = static_cast<Real>(p_prime(i));
        if (!Kokkos::isfinite(corr)) {
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        add_checked(pressure, i, alpha_p * corr, flags);
    }
};

/// @brief Shared implementation for the global pure-Neumann RHS compatibility reduction.
/// @tparam Exec Kokkos execution space used to reduce the device views.
/// @tparam Space Memory space of the optional mesh view.
/// @tparam RhsView Readable rank-one owned-cell RHS view.
/// @tparam FluxView Readable rank-one face mass flow rate view (empty when unused).
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param exec Execution space instance used for local reductions.
/// @param rhs Pressure-correction RHS over owned cells (before pinning).
/// @param mass_flux Optional face mass flow rates for boundary-flux imbalance and scaling.
/// @param inner_faces First boundary face ID in `mass_flux`.
/// @param total_faces End of the boundary face range in `mass_flux`.
/// @param include_boundary_flux True when `mass_flux` supplies the boundary flux range.
/// @param local_anchor True when this rank has a local Dirichlet diffusion anchor.
/// @param options Tolerance and failure policy.
/// @return Global `CompatibilityReport`.
template<class Exec, class RhsView, class FluxView>
CompatibilityReport check_compatibility_impl(mpi::CommView comm, const Exec& exec, RhsView rhs,
                                             FluxView mass_flux, LocalIndex inner_faces,
                                             LocalIndex total_faces, bool include_boundary_flux,
                                             bool local_anchor, const CompatibilityOptions& options) {
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    return mpi::guarded([&]() -> CompatibilityReport {
        mpi::require(std::isfinite(options.relative_tolerance) && options.relative_tolerance >= AccumulationReal{0} &&
                         std::isfinite(options.absolute_tolerance) && options.absolute_tolerance >= AccumulationReal{0},
                     "Incompressible continuity: compatibility tolerances must be finite and nonnegative");
        const LocalIndex n_own = static_cast<LocalIndex>(rhs.extent(0));
        scalar::detail::validate_view<Exec>(rhs, static_cast<std::size_t>(n_own));
        if (include_boundary_flux)
            scalar::detail::validate_view<Exec>(mass_flux, static_cast<std::size_t>(total_faces));

        const int local_flag = local_anchor ? 1 : 0;
        const bool anchored = mpi::allreduce<mpi::Reduction::logical_or>(comm, local_flag) != 0;
        if (anchored) return {true, true, AccumulationReal{0}, AccumulationReal{0}, AccumulationReal{0}};

        SumPair rhs_sums{};
        if (n_own > 0) {
            Kokkos::parallel_reduce("incompressible/continuity_rhs_sum", Policy(exec, 0, n_own),
                SignedAndAbsSum<RhsView>{rhs}, rhs_sums);
        }
        SumPair bf_sums{};
        if (include_boundary_flux && total_faces > inner_faces) {
            Kokkos::parallel_reduce("incompressible/continuity_boundary_sum",
                Policy(exec, inner_faces, total_faces),
                SignedAndAbsSum<FluxView>{mass_flux}, bf_sums);
        }

        const std::array<AccumulationReal, 4> local{
            rhs_sums.signed_sum, rhs_sums.abs_sum, bf_sums.signed_sum, bf_sums.abs_sum};
        std::array<AccumulationReal, 4> global{};
        mpi::allreduce<mpi::Reduction::sum>(comm, std::span<const AccumulationReal>{local},
                                            std::span<AccumulationReal>{global});

        const AccumulationReal imbalance = global[0];
        const AccumulationReal scale = std::max(global[1], global[3]);
        const AccumulationReal bf_net = global[2];
        const bool finite = std::isfinite(imbalance) && std::isfinite(scale) && std::isfinite(bf_net);
        const AccumulationReal limit = options.absolute_tolerance + options.relative_tolerance * scale;
        const bool compatible = finite && (std::abs(imbalance) <= limit);
        if (!compatible && options.fail_on_incompatible)
            mpi::fatal("Incompressible continuity: incompatible pure-Neumann pressure-correction RHS");
        return {false, compatible, imbalance, scale, bf_net};
    });
}

} // namespace detail

/// @brief Adds `-sum(m_f^*) - V_P * d(rho)/dt` to the pressure-correction RHS using cell gather.
/// @tparam Real Floating-point type used for the volumetric mass time-derivative term.
/// @tparam Space Kokkos memory space of the borrowed mesh and adjacency views.
/// @tparam RhsView Writable rank-one owned-cell RHS view (`extent == n_own`).
/// @tparam FluxView Readable rank-one signed face mass flow rate view (`extent >= n_faces`).
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam MassTimeDerivative `NoMassTimeDerivative` (default) or callable `d_rho_dt(std::size_t cell)`.
/// @param mesh Borrowed device mesh with `faces_grouped == true`, `FaceCells`, `CellGeometry`, and `FaceGeometry`.
/// @param connectivity Cell-to-face adjacency (`CellFaces`) for owned cells.
/// @param rhs Initialized owned-cell pressure-correction RHS (incremented in place).
/// @param mass_flux Predicted signed face mass flow rates `m_f^*` (positive owner-to-neighbour / outward).
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @param mass_time_derivative Optional `d(rho)/dt` cell provider; defaults to `NoMassTimeDerivative{}` (constant density).
/// @details Uses atomic-free cell gather matching the repository's row-assembly pattern. Internal faces
/// contribute `+m_f^*` on the owner side and `-m_f^*` on the neighbour side. Under `NoMassTimeDerivative`,
/// the volumetric density-rate term is skipped at compile time.
template<class Real = ComputeReal, class Space, class RhsView, class FluxView, class Status,
         class MassTimeDerivative = NoMassTimeDerivative>
void add_continuity_source_async(mesh::device::MeshView<Space> mesh,
                                 mesh::device::AuxConnectivityView<Space> connectivity,
                                 RhsView rhs, FluxView mass_flux, Status& status,
                                 MassTimeDerivative mass_time_derivative = {}) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(std::is_floating_point_v<Real>);
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible continuity: mesh memory space is not accessible from execution space");

    mpi::guarded([&] {
        detail::validate_face_mesh(mesh, "Incompressible continuity");
        const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
        const auto faces = static_cast<std::size_t>(mesh.sizes.n_faces);
        detail::validate_cell_faces(mesh, connectivity, mesh.sizes.n_own > 0, "Incompressible continuity");
        scalar::detail::validate_output<Exec>(rhs, owned);
        mpi::require(rhs.extent(0) == owned,
                     "Incompressible continuity: RHS extent must match owned cell count");
        scalar::detail::validate_view<Exec>(mass_flux, faces);
        if (mesh.sizes.n_own == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/continuity_source",
            Range(exec, 0, mesh.sizes.n_own),
            detail::ContinuitySourceKernel<Space, Real, RhsView, FluxView, MassTimeDerivative, Flags>{
                mesh, connectivity, rhs, mass_flux, mass_time_derivative, flags});
    });
}

/// @brief Collectively checks global anchor presence and pure-Neumann RHS compatibility before pinning.
/// @tparam Exec Kokkos execution space used for device reductions.
/// @tparam RhsView Readable rank-one owned-cell RHS view (`extent == n_own`).
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param exec Execution space instance used for local reductions.
/// @param rhs Fully assembled pressure-correction RHS over owned cells (must be read BEFORE pinning).
/// @param local_anchor Result of `transport::scalar::has_local_diffusion_anchor(report)` on this rank.
/// @param options Compatibility tolerances and failure policy.
/// @return `CompatibilityReport` with global anchor status, imbalance, and reference scale.
/// @details Blocking and collective: call on every rank in `comm` before `pin_pressure_system_async()`,
/// because zeroing `b_k` hides any global imbalance. Assumes a single connected mesh domain.
template<class Exec, class RhsView>
[[nodiscard]] CompatibilityReport check_pressure_compatibility(
    mpi::CommView comm, const Exec& exec, RhsView rhs, bool local_anchor,
    const CompatibilityOptions& options = {}) {
    Kokkos::View<const AccumulationReal*, typename Exec::memory_space> empty_flux;
    return detail::check_compatibility_impl(comm, exec, rhs, empty_flux, 0, 0, false, local_anchor, options);
}

/// @brief Collectively checks global anchor presence and pure-Neumann RHS compatibility using boundary flux scale.
/// @tparam Exec Kokkos execution space used for device reductions.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam RhsView Readable rank-one owned-cell RHS view (`extent == n_own`).
/// @tparam FluxView Readable rank-one signed face mass flow rate view (`extent >= n_faces`).
/// @param comm Live MPI communicator spanning all mesh partitions.
/// @param exec Execution space instance used for local reductions.
/// @param mesh Borrowed device mesh view supplying `n_inner_faces` and `n_faces`.
/// @param rhs Fully assembled pressure-correction RHS over owned cells (must be read BEFORE pinning).
/// @param mass_flux Predicted face mass flow rates `m_f^*` used for boundary flux imbalance and scale.
/// @param local_anchor Result of `transport::scalar::has_local_diffusion_anchor(report)` on this rank.
/// @param options Compatibility tolerances and failure policy.
/// @return `CompatibilityReport` including the global net outward boundary flux when unanchored.
/// @details Blocking and collective: call before `pin_pressure_system_async()`. Internal nonorthogonal
/// flux corrections cancel identically across owned faces, leaving boundary imbalance, any `int d(rho)/dt dV`,
/// and rounding error. Assumes a single connected mesh domain.
template<class Exec, class Space, class RhsView, class FluxView>
[[nodiscard]] CompatibilityReport check_pressure_compatibility(
    mpi::CommView comm, const Exec& exec, mesh::device::MeshView<Space> mesh,
    RhsView rhs, FluxView mass_flux, bool local_anchor,
    const CompatibilityOptions& options = {}) {
    mpi::require(mesh.sizes.faces_grouped && mesh.sizes.n_own >= 0 &&
                     mesh.sizes.n_inner_faces >= 0 && mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                     rhs.extent(0) == static_cast<std::size_t>(mesh.sizes.n_own),
                 "Incompressible continuity: mesh/RHS mismatch in compatibility check");
    return detail::check_compatibility_impl(
        comm, exec, rhs, mass_flux, mesh.sizes.n_inner_faces, mesh.sizes.n_faces,
        true, local_anchor, options);
}

/// @brief Corrects face mass flow rates using solved `p'^{(k+1)}` and the frozen correction from the last Poisson RHS.
/// @tparam Real Floating-point arithmetic type matching the Poisson `DiffusionOperator`.
/// @tparam Space Kokkos memory space of the borrowed mesh and optional metric cache.
/// @tparam PressureView `PressureProjectionView` (for `p'`) or `boundary::scalar::Manager` matching `mesh`.
/// @tparam FluxStarView Readable rank-one predicted face mass flow rate view (`m_f^*`, `extent >= n_faces`).
/// @tparam FluxOutView Writable rank-one output view (`extent >= n_faces`; may alias `FluxStarView`).
/// @tparam PressureCorrView Readable rank-one `p'^{(k+1)}` view (`extent >= n_cells`, ghosts MUST be current).
/// @tparam Diffusivity Coefficient provider matching the Poisson `DiffusionOperator` (e.g. `PressureDiffusivity`).
/// @tparam Status Diagnostic status registering `transport::scalar::DiagnosticGroup` and `DiagnosticGroup`.
/// @tparam Correction Gradient correction policy matching the frozen `grad(p')^{(k)}` of the last Poisson solve.
/// @param mesh Borrowed device mesh with `faces_grouped == true`, `FaceCells`, `CellGeometry`, and `FaceGeometry`.
/// @param aux_geometry Optional cached diffusion metrics matching the Poisson solve.
/// @param pressure_view Pressure-correction boundary view (`PressureOutlet -> FixedValue{0}`, others `NormalGradient{0}`).
/// @param mass_flux_star Predicted face mass flow rates `m_f^*`.
/// @param mass_flux_out Output corrected face mass flow rates `m_f` (in-place aliasing with `mass_flux_star` is supported).
/// @param p_prime Solved pressure correction `p'^{(k+1)}` after MPI halo exchange.
/// @param diffusivity Positive diffusivity coefficient provider matching the Poisson matrix (`Gamma_f = rho_f * d_bar_f`).
/// @param status Open diagnostic batch registering scalar and incompressible diagnostic groups.
/// @param correction Frozen gradient correction matching the last Poisson RHS assembly (before overwriting `grad(p')`).
/// @param time Physical evaluation time passed to face and boundary providers.
/// @details Call strictly AFTER halo-exchanging `p'^{(k+1)}` and BEFORE overwriting the frozen `grad(p')^{(k)}`
/// used in the last Poisson RHS assembly. Applies `m_f = m_f^* + a_f * (p'_O - p'_N) + c_f^{(k)}` on inner faces
/// and `m_f = m_f^* + a_b * p'_O + c_b^{(k)}` on boundary faces (zero on Neumann patches). Note: `boundary_flux`
/// sets `scalar::detail::HasAnchor` on Dirichlet outlets; open a fresh diagnostic batch before the next Poisson assembly.
template<class Real = ComputeReal, class Space, class PressureView,
         class FluxStarView, class FluxOutView, class PressureCorrView,
         class Diffusivity, class Status,
         class Correction = numerics::gradient::NoCorrection>
void correct_face_fluxes_async(mesh::device::MeshView<Space> mesh,
                               mesh::device::AuxGeometryView<Space> aux_geometry,
                               const PressureView& pressure_view,
                               FluxStarView mass_flux_star, FluxOutView mass_flux_out,
                               PressureCorrView p_prime, Diffusivity diffusivity,
                               Status& status, Correction correction = {},
                               std::type_identity_t<Real> time = Real{0}) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using ScalarFlags = diagnostics::DeviceFlags<scalar::DiagnosticGroup>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;
    using CondReal = detail::scalar_boundary_real_t<PressureView>;

    static_assert(std::is_floating_point_v<Real>);
    static_assert(std::is_same_v<Real, CondReal>,
                  "Incompressible continuity: Real must match the pressure boundary view's scalar type");
    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible continuity: mesh memory space is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(std::isfinite(time), "Incompressible continuity: time must be finite");
        detail::validate_face_mesh(mesh, "Incompressible continuity");
        detail::validate_boundary_mesh(mesh, pressure_view, "Incompressible continuity");

        const auto faces = static_cast<std::size_t>(mesh.sizes.n_faces);
        const auto cells = static_cast<std::size_t>(mesh.sizes.n_cells);
        scalar::detail::validate_view<Exec>(mass_flux_star, faces);
        scalar::detail::validate_output<Exec>(mass_flux_out, faces);
        scalar::detail::validate_view<Exec>(p_prime, cells);
        detail::validate_diffusivity_provider<Exec>(mesh, diffusivity);
        detail::validate_correction<Exec>(correction, cells);

        const auto& exec = status.execution_space_instance();
        mpi::require(pressure_view.execution_space() == exec,
                     "Incompressible continuity: pressure boundary view execution instance mismatch");
        if (mesh.sizes.n_faces == 0) return;

        const auto scalar_flags = status.template device_flags<scalar::DiagnosticGroup>(exec);
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        const auto law = transport::IsotropicDiffusion<Diffusivity>{diffusivity};
        const scalar::diffusion::StencilData<Space> stencil(mesh, {}, aux_geometry);
        if (mesh.sizes.n_inner_faces > 0) {
            Kokkos::parallel_for("incompressible/correct_inner_fluxes",
                Range(exec, 0, mesh.sizes.n_inner_faces),
                detail::CorrectInnerFluxKernel<Space, Real, FluxStarView, FluxOutView,
                                               PressureCorrView, Diffusivity, Correction, ScalarFlags, Flags>{
                    stencil, mesh.sizes.n_own, mesh.sizes.n_cells,
                    mass_flux_star, mass_flux_out, p_prime, law, correction, scalar_flags, flags, time});
        }
        pressure_view.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/correct_boundary_fluxes",
                Range(exec, range.begin, range.end),
                detail::CorrectBoundaryFluxKernel<Space, Real, C, FluxStarView, FluxOutView,
                                                  PressureCorrView, Diffusivity, Correction, ScalarFlags, Flags>{
                    pressure_view.geometry_view(), mesh.sizes.n_own, condition,
                    mass_flux_star, mass_flux_out, p_prime, law, correction, scalar_flags, flags, time});
        });
    });
}

/// @brief Populates extended boundary face slots of `p` or `p'` using a scalar boundary projection view.
/// @tparam PressureView `PressureProjectionView` or `boundary::scalar::Manager`.
/// @tparam FieldView Writable extended rank-one scalar view (`extent >= required_field_size()`).
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @tparam Correction Explicit tangential correction policy (defaults to `NoCorrection`).
/// @tparam Law Flux-to-gradient law (defaults to `boundary::scalar::NoFluxLaw`).
/// @param pressure_view Finalized pressure or pressure-correction boundary view.
/// @param field Extended scalar field whose cell values are already populated (including ghosts).
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
/// @param correction Explicit tangential correction (typically `GradientCorrection{grad}`).
/// @param time Physical evaluation time passed to profile providers.
/// @param law Optional flux law used only if `pressure_view` binds a `FixedFlux` patch.
/// @details Call after halo-exchanging `p'^{(k+1)}` and before calling `GradientOperator` when the gradient
/// scheme requires boundary face slots.
template<class PressureView, class FieldView, class Status,
         class Correction = numerics::gradient::NoCorrection,
         class Law = boundary::scalar::NoFluxLaw>
void fill_pressure_boundary_async(const PressureView& pressure_view, FieldView field, Status& status,
                                  Correction correction = {},
                                  std::type_identity_t<detail::scalar_boundary_real_t<PressureView>> time = 0,
                                  Law law = {}) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Space = typename std::remove_cvref_t<decltype(pressure_view.geometry_view())>::memory_space;
    using Real = detail::scalar_boundary_real_t<PressureView>;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible,
                  "Incompressible continuity: boundary geometry memory space is not accessible from execution space");

    mpi::guarded([&] {
        mpi::require(std::isfinite(time), "Incompressible continuity: time must be finite");
        const auto& exec = status.execution_space_instance();
        mpi::require(pressure_view.execution_space() == exec,
                     "Incompressible continuity: pressure boundary view execution instance mismatch");
        const LocalIndex n_own = [&] {
            if constexpr (requires { pressure_view.owned_cells(); })
                return static_cast<LocalIndex>(pressure_view.owned_cells());
            else if constexpr (requires { pressure_view.layout().owned_cells(); })
                return static_cast<LocalIndex>(pressure_view.layout().owned_cells());
            else
                return pressure_view.geometry_view().n_cells;
        }();
        scalar::detail::validate_output<Exec>(field, pressure_view.required_field_size());
        detail::validate_correction<Exec>(correction, static_cast<std::size_t>(n_own));

        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        pressure_view.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            Kokkos::parallel_for("incompressible/fill_pressure_boundary",
                Range(exec, range.begin, range.end),
                detail::FillPressureBoundaryKernel<Space, Real, C, FieldView, Law, Correction, Flags>{
                    pressure_view.geometry_view(), n_own, condition, field, law, correction, flags, time});
        });
    });
}

/// @brief Updates owned cell velocity via `u_P <- u_P^* - d_P * grad(p')_P`.
/// @tparam Real Floating-point arithmetic type used for the update increment.
/// @tparam Ux Writable rank-one x-velocity view (`extent >= n_own`).
/// @tparam Uy Writable rank-one y-velocity view (`extent >= n_own`).
/// @tparam Uz Writable rank-one z-velocity view (`extent >= n_own`).
/// @tparam DView Readable rank-one `d_P = V_P / a_P_eff` view (`extent >= n_own`).
/// @tparam GradPPrime Device-callable cell gradient reader for `p'^{(k+1)}` covering `n_own`.
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @param n_own Number of owned cells updated on this rank (ghost slots are left untouched).
/// @param u_x Cell x-velocity updated in place on `[0, n_own)`.
/// @param u_y Cell y-velocity updated in place on `[0, n_own)`.
/// @param u_z Cell z-velocity updated in place on `[0, n_own)`.
/// @param d_p Momentum coefficient ratio `d_P = V_P / a_P_eff`.
/// @param grad_p_prime Recomputed cell gradient `grad(p')^{(k+1)}` covering `[0, n_own)`.
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
template<class Real = ComputeReal, class Ux, class Uy, class Uz, class DView, class GradPPrime, class Status>
void apply_velocity_correction_async(LocalIndex n_own, Ux u_x, Uy u_y, Uz u_z,
                                     DView d_p, GradPPrime grad_p_prime, Status& status) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(std::is_floating_point_v<Real>);

    mpi::guarded([&] {
        mpi::require(n_own >= 0, "Incompressible continuity: n_own must be nonnegative");
        const auto owned = static_cast<std::size_t>(n_own);
        scalar::detail::validate_output<Exec>(u_x, owned);
        scalar::detail::validate_output<Exec>(u_y, owned);
        scalar::detail::validate_output<Exec>(u_z, owned);
        scalar::detail::validate_view<Exec>(d_p, owned);
        detail::validate_gradients<Exec>(grad_p_prime, owned);
        if (owned == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/update_velocity", Range(exec, 0, owned),
            detail::UpdateVelocityKernel<Real, Ux, Uy, Uz, DView, GradPPrime, Flags>{
                u_x, u_y, u_z, d_p, grad_p_prime, flags});
    });
}

/// @brief Updates owned cell pressure via `p_P <- p_P + alpha_p * p'_P`.
/// @tparam Real Floating-point arithmetic type used for the update increment.
/// @tparam PView Writable rank-one cell pressure view (`extent >= n_own`).
/// @tparam PPrimeView Readable rank-one cell pressure-correction view (`extent >= n_own`).
/// @tparam Status Diagnostic status registering `transport::incompressible::DiagnosticGroup`.
/// @param n_own Number of owned cells updated on this rank (ghost slots are left untouched).
/// @param pressure Cell pressure updated in place on `[0, n_own)`.
/// @param p_prime Solved pressure correction `p'^{(k+1)}`.
/// @param alpha_p Pressure under-relaxation factor, finite and in `(0, 1]`.
/// @param status Open diagnostic batch registering `transport::incompressible::DiagnosticGroup`.
template<class Real = ComputeReal, class PView, class PPrimeView, class Status>
void apply_pressure_correction_async(LocalIndex n_own, PView pressure, PPrimeView p_prime,
                                     std::type_identity_t<Real> alpha_p, Status& status) {
    using Exec = typename std::remove_cvref_t<Status>::execution_space;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Flags = diagnostics::DeviceFlags<DiagnosticGroup>;

    static_assert(std::is_floating_point_v<Real>);

    mpi::guarded([&] {
        mpi::require(n_own >= 0, "Incompressible continuity: n_own must be nonnegative");
        mpi::require(std::isfinite(alpha_p) && alpha_p > Real{0} && alpha_p <= Real{1},
                     "Incompressible continuity: alpha_p must be finite and in (0, 1]");
        const auto owned = static_cast<std::size_t>(n_own);
        scalar::detail::validate_output<Exec>(pressure, owned);
        scalar::detail::validate_view<Exec>(p_prime, owned);
        if (owned == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/update_pressure", Range(exec, 0, owned),
            detail::UpdatePressureKernel<Real, PView, PPrimeView, Flags>{
                pressure, p_prime, alpha_p, flags});
    });
}

} // namespace krona::transport::incompressible

namespace krona::transport::scalar::diffusion {

/// @brief Marks `PressureDiffusivity` as requiring a valid geometric owner weight on interior faces.
/// @tparam Density Face density provider type.
/// @tparam DView Cell `d_P` view type.
template<class Density, class DView>
inline constexpr bool needs_geometric_weight<incompressible::PressureDiffusivity<Density, DView>> = true;

} // namespace krona::transport::scalar::diffusion
