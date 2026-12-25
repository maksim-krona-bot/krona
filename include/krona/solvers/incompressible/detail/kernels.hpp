#pragma once

#include <krona/boundary/geometry_view.hpp>
#include <krona/boundary/physical/evaluate.hpp>
#include <krona/boundary/physical/models.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/physical/relations.hpp>
#include <krona/diagnostics/layout.hpp>
#include <krona/math/vector3.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/transport/scalar/diffusion/stencil_data.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_NumericTraits.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace krona::solvers::incompressible::detail {

/// @brief Names of diagnostic flags recorded by solver-local helper kernels.
enum class SolverFlag {
    BadBoundary, ///< Invalid or unsupported physical boundary condition or geometry.
    BadBackflow, ///< Reverse flow rejected or invalid at a pressure outlet.
    BadSystem,   ///< Nonfinite or unrepresentable field, flux, or residual value.
    Count        ///< Number of solver-local diagnostic slots.
};

/// @brief Diagnostic flag layout for solver-local initialization and update kernels.
struct SolverDiagnosticGroup : diagnostics::Layout<SolverFlag::Count, std::int32_t> {
    /// @brief Reports the first error flag set in this group.
    /// @tparam Read Callable reading a slot count from the completed report.
    /// @param read Reads a host flag count by its `SolverFlag` value.
    template<class Read>
    static void check(Read read) {
        mpi::require(read(SolverFlag::BadBoundary) == 0,
                     "Incompressible solver: unsupported or invalid boundary condition");
        mpi::require(read(SolverFlag::BadBackflow) == 0,
                     "Incompressible solver: reverse flow at pressure outlet rejected or invalid");
        mpi::require(read(SolverFlag::BadSystem) == 0,
                     "Incompressible solver: nonfinite or unrepresentable field, flux, or residual value");
    }
};

/// @brief Device error sink capturing `boundary::physical::evaluate_face` failures without aborting.
struct EvaluationErrors {
    bool* bad = nullptr; ///< Set to `true` when boundary evaluation reports an error.

    /// @brief Records a boundary evaluation failure.
    KOKKOS_INLINE_FUNCTION void fail(boundary::physical::Error, const char*) const { *bad = true; }

    /// @brief Reports whether a failure occurred.
    /// @return True after `fail()` has been invoked.
    KOKKOS_INLINE_FUNCTION bool failed() const { return *bad; }
};

/// @brief True for built-in no-slip wall conditions.
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Scalar type of the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_no_slip_wall =
    std::is_same_v<Numeric, boundary::physical::AdiabaticWall<Real>> ||
    std::is_same_v<Numeric, boundary::physical::IsothermalWall<Real>> ||
    std::is_same_v<Numeric, boundary::physical::HeatFluxWall<Real>>;

/// @brief True for slip walls and symmetry planes.
/// @tparam Numeric Sampled numeric condition type.
/// @tparam Real Scalar type of the condition parameters.
template<class Numeric, class Real>
inline constexpr bool is_slip_or_symmetry =
    std::is_same_v<Numeric, boundary::physical::SlipWall<Real>> ||
    std::is_same_v<Numeric, boundary::physical::Symmetry>;

/// @brief Zero-overhead default tag for zero volumetric momentum body force.
struct NoMomentumSource {};

/// @brief Zero-overhead default tag for projecting physical pressure BCs from the physical boundary manager.
struct DefaultPressureBoundary {};

/// @brief Extracts the scalar type configured on a physical boundary manager.
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
template<class Manager>
using boundary_real_t = std::remove_cvref_t<decltype(Manager::state_type::pressure)>;

/// @brief Evaluates backflow velocity at a `PressureOutlet` using `boundary::physical::evaluate_face`.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Condition Direct or profiled `boundary::physical::PressureOutlet<Real>`.
/// @param condition Outlet condition assigned to the active patch.
/// @param c Boundary face context supplying outward normal and evaluation time.
/// @param normal_speed Signed outward normal velocity (`< 0`).
/// @param velocity_out Receives the resolved Cartesian backflow velocity on success.
/// @return True when backflow is permitted and finite; false otherwise.
template<class Real, class Condition>
KOKKOS_INLINE_FUNCTION bool try_backflow_velocity(const Condition& condition,
                                                  const boundary::FaceContext<Real>& c,
                                                  Real normal_speed,
                                                  math::Vector3<Real>& velocity_out) {
    if (!Kokkos::isfinite(normal_speed) || !(normal_speed < Real{0})) return false;
    bool bad = false;
    const boundary::physical::Incompressible<thermodynamics::ConstantDensity<Real>, false> model{{Real{1}}};
    const flow::Primitive<Real, false> inside{Real{0}, boundary::physical::normal(c) * normal_speed};
    const auto face = boundary::physical::evaluate_face(
        condition, c, inside, model, boundary::scalar::NoFluxLaw{},
        boundary::physical::Corrections<>{}, EvaluationErrors{&bad});
    if (bad || !math::isfinite(face.velocity)) return false;
    velocity_out = face.velocity;
    return true;
}

/// @brief Adapts three cell-gradient readers into a tangential velocity increment provider.
/// @tparam GradX Cell-gradient reader for x-velocity.
/// @tparam GradY Cell-gradient reader for y-velocity.
/// @tparam GradZ Cell-gradient reader for z-velocity.
template<class GradX, class GradY, class GradZ>
struct VelocityGradientCorrection {
    GradX x; ///< Gradient reader for x-velocity.
    GradY y; ///< Gradient reader for y-velocity.
    GradZ z; ///< Gradient reader for z-velocity.

    /// @brief Checks all three component gradient readers cover `count` cells on `Exec`.
    /// @tparam Exec Kokkos execution space that will read the gradients.
    /// @param count Minimum number of cells required.
    template<class Exec>
    void validate(std::size_t count) const {
        x.template validate<Exec>(count);
        y.template validate<Exec>(count);
        z.template validate<Exec>(count);
    }

    /// @brief Evaluates the tangential velocity increment `dot(grad(u)_owner, f - c_owner)`.
    /// @tparam Real Floating-point type of the face context and returned vector.
    /// @param c Boundary face context supplying owner cell ID and tangential displacement.
    /// @return Explicit tangential velocity increment vector.
    template<class Real>
    KOKKOS_INLINE_FUNCTION math::Vector3<Real> operator()(const boundary::FaceContext<Real>& c) const {
        return {numerics::gradient::GradientCorrection<GradX>{x}(c),
                numerics::gradient::GradientCorrection<GradY>{y}(c),
                numerics::gradient::GradientCorrection<GradZ>{z}(c)};
    }
};

/// @brief Wraps a 3-component velocity view as a device reader returning `math::Vector3<Real>`.
/// @tparam Ux Readable rank-one x-velocity view.
/// @tparam Uy Readable rank-one y-velocity view.
/// @tparam Uz Readable rank-one z-velocity view.
/// @tparam Real Floating-point type returned to boundary kernels.
template<class Ux, class Uy, class Uz, class Real>
struct VelocityReader {
    Ux u_x; ///< Cell x-velocity view.
    Uy u_y; ///< Cell y-velocity view.
    Uz u_z; ///< Cell z-velocity view.

    /// @brief Reads the velocity vector at `cell`.
    /// @param cell Local cell index.
    /// @return Cartesian velocity converted to `Real`.
    KOKKOS_INLINE_FUNCTION math::Vector3<Real> operator()(std::size_t cell) const {
        return {static_cast<Real>(u_x(cell)),
                static_cast<Real>(u_y(cell)),
                static_cast<Real>(u_z(cell))};
    }
};

/// @brief Initializes interior/interface face mass fluxes from interpolated cell velocity.
/// @tparam Space Memory space of the borrowed mesh and geometry views.
/// @tparam Real Floating-point arithmetic type.
/// @tparam FluxOut Writable rank-one face mass flow rate view.
/// @tparam Ux Readable rank-one x-velocity view (`extent >= n_cells`).
/// @tparam Uy Readable rank-one y-velocity view (`extent >= n_cells`).
/// @tparam Uz Readable rank-one z-velocity view (`extent >= n_cells`).
/// @tparam Flags Writable device flags for `SolverDiagnosticGroup`.
template<class Space, class Real, class FluxOut, class Ux, class Uy, class Uz, class Flags>
struct InitialInnerMassFluxKernel {
    transport::scalar::diffusion::StencilData<Space> stencil; ///< Mesh geometry and optional cached metrics.
    LocalIndex n_own;                                         ///< Number of owned cells on this rank.
    LocalIndex n_cells;                                       ///< Total real cells (owned plus MPI ghosts).
    FluxOut mass_flux;                                        ///< Output signed face mass flow rate view.
    Ux u_x;                                                   ///< Cell x-velocity with current ghosts.
    Uy u_y;                                                   ///< Cell y-velocity with current ghosts.
    Uz u_z;                                                   ///< Cell z-velocity with current ghosts.
    Real density;                                             ///< Constant positive fluid density.
    Flags flags;                                              ///< Batch diagnostics.
    Real time;                                                ///< Evaluation time.

    /// @brief Computes `rho * A_f * dot(u_bar_f, n_f)` for one interior or interface face.
    /// @param face Local face index in `[0, n_inner_faces)`.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Storage = typename FluxOut::non_const_value_type;
        const auto metrics = stencil.template interior<Real, true>(face, time);
        const auto& c = metrics.context;
        if (c.owner < 0 || c.owner >= n_own || c.neighbour < 0 || c.neighbour >= n_cells ||
            !Kokkos::isfinite(c.owner_weight) || !(c.owner_weight >= Real{0} && c.owner_weight <= Real{1}) ||
            !Kokkos::isfinite(c.area) || c.area < Real{0}) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        const std::size_t o = static_cast<std::size_t>(c.owner);
        const std::size_t nb = static_cast<std::size_t>(c.neighbour);
        const Real w_o = c.owner_weight;
        const Real w_n = Real{1} - w_o;
        const math::Vector3<Real> u_bar{
            w_o * static_cast<Real>(u_x(o)) + w_n * static_cast<Real>(u_x(nb)),
            w_o * static_cast<Real>(u_y(o)) + w_n * static_cast<Real>(u_y(nb)),
            w_o * static_cast<Real>(u_z(o)) + w_n * static_cast<Real>(u_z(nb))};
        const math::Vector3<Real> n{c.nx, c.ny, c.nz};
        const Real mf = density * c.area * u_bar.dot(n);
        const Storage stored = static_cast<Storage>(mf);
        if (!math::isfinite(u_bar) || !Kokkos::isfinite(mf) || !Kokkos::isfinite(stored)) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        mass_flux(static_cast<std::size_t>(face)) = stored;
    }
};

/// @brief Initializes boundary face mass fluxes on one physical patch.
/// @tparam Space Memory space of the borrowed boundary geometry.
/// @tparam Real Floating-point arithmetic type.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical condition stored on the active patch.
/// @tparam FluxOut Writable rank-one face mass flow rate view.
/// @tparam Ux Readable rank-one x-velocity view (`extent >= n_own`).
/// @tparam Uy Readable rank-one y-velocity view (`extent >= n_own`).
/// @tparam Uz Readable rank-one z-velocity view (`extent >= n_own`).
/// @tparam Flags Writable device flags for `SolverDiagnosticGroup`.
template<class Space, class Real, class CondReal, class Condition,
         class FluxOut, class Ux, class Uy, class Uz, class Flags>
struct InitialBoundaryMassFluxKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh boundary geometry.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    Condition condition;                    ///< Physical boundary condition for the active patch.
    FluxOut mass_flux;                      ///< Output signed face mass flow rate view.
    Ux u_x;                                 ///< Cell x-velocity.
    Uy u_y;                                 ///< Cell y-velocity.
    Uz u_z;                                 ///< Cell z-velocity.
    Real density;                           ///< Constant positive fluid density.
    Flags flags;                            ///< Batch diagnostics.
    Real time;                              ///< Evaluation time passed to profile providers.

    /// @brief Computes the outward boundary mass flow rate on one face.
    /// @param face Local boundary face index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Storage = typename FluxOut::non_const_value_type;
        const auto c = geometry.template context<Real>(face, time);
        const auto numeric = boundary::physical::sample_condition(condition, c);
        using Numeric = std::remove_cvref_t<decltype(numeric)>;

        if (c.owner < 0 || c.owner >= n_own || !Kokkos::isfinite(c.area) || c.area < Real{0}) {
            flags.set(SolverFlag::BadBoundary);
            return;
        }
        const auto normal = boundary::physical::normal(c);
        Real mf = Real{0};

        if constexpr (is_no_slip_wall<Numeric, CondReal> ||
                      std::is_same_v<Numeric, boundary::physical::VelocityInlet<CondReal>>) {
            const auto u_face = math::cast<Real>(numeric.velocity);
            if (!math::isfinite(u_face)) {
                flags.set(SolverFlag::BadBoundary);
                return;
            }
            mf = density * c.area * u_face.dot(normal);
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::SlipWall<CondReal>>) {
            const auto u_wall = math::cast<Real>(numeric.velocity);
            if (!math::isfinite(u_wall)) {
                flags.set(SolverFlag::BadBoundary);
                return;
            }
            mf = density * c.area * u_wall.dot(normal);
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::Symmetry>) {
            mf = Real{0};
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<CondReal>>) {
            const std::size_t o = static_cast<std::size_t>(c.owner);
            const math::Vector3<Real> u_o{
                static_cast<Real>(u_x(o)), static_cast<Real>(u_y(o)), static_cast<Real>(u_z(o))};
            if (!math::isfinite(u_o)) {
                flags.set(SolverFlag::BadSystem);
                return;
            }
            const Real u_n = u_o.dot(normal);
            if (u_n < Real{0}) {
                math::Vector3<Real> u_back{};
                if (!try_backflow_velocity(condition, c, u_n, u_back)) {
                    flags.set(SolverFlag::BadBackflow);
                    return;
                }
                mf = density * c.area * u_back.dot(normal);
            } else {
                mf = density * c.area * u_n;
            }
        } else {
            flags.set(SolverFlag::BadBoundary);
            return;
        }

        const Storage stored = static_cast<Storage>(mf);
        if (!Kokkos::isfinite(mf) || !Kokkos::isfinite(stored)) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        mass_flux(static_cast<std::size_t>(face)) = stored;
    }
};

/// @brief Populates extended boundary face slots of `(u_x, u_y, u_z)` for one physical patch.
/// @tparam Space Memory space of the borrowed boundary geometry.
/// @tparam Real Floating-point arithmetic type.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical condition stored on the active patch.
/// @tparam Ux Writable extended x-velocity view.
/// @tparam Uy Writable extended y-velocity view.
/// @tparam Uz Writable extended z-velocity view.
/// @tparam Correction Explicit tangential velocity increment provider.
/// @tparam Flags Writable device flags for `SolverDiagnosticGroup`.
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
            flags.set(SolverFlag::BadBoundary);
            return;
        }
        const auto delta = math::cast<Real>(correction(c));
        if (!math::isfinite(delta)) {
            flags.set(SolverFlag::BadSystem);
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
                flags.set(SolverFlag::BadBoundary);
                return;
            }
        } else if constexpr (is_slip_or_symmetry<Numeric, CondReal>) {
            math::Vector3<Real> wall{};
            if constexpr (std::is_same_v<Numeric, boundary::physical::SlipWall<CondReal>>) {
                wall = math::cast<Real>(numeric.velocity);
                if (!math::isfinite(wall)) {
                    flags.set(SolverFlag::BadBoundary);
                    return;
                }
            }
            if (!math::isfinite(u_o)) {
                flags.set(SolverFlag::BadSystem);
                return;
            }
            u_face = boundary::physical::slip_relation(c, wall, delta).face_value(u_o);
        } else if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<CondReal>>) {
            if (!math::isfinite(u_o)) {
                flags.set(SolverFlag::BadSystem);
                return;
            }
            const auto reconstructed = u_o + delta;
            const Real u_n = reconstructed.dot(boundary::physical::normal(c));
            if (u_n < Real{0}) {
                if (!try_backflow_velocity(condition, c, u_n, u_face)) {
                    flags.set(SolverFlag::BadBackflow);
                    return;
                }
            } else {
                u_face = reconstructed;
            }
        } else {
            flags.set(SolverFlag::BadBoundary);
            return;
        }

        const Storage sx = static_cast<Storage>(u_face.x);
        const Storage sy = static_cast<Storage>(u_face.y);
        const Storage sz = static_cast<Storage>(u_face.z);
        if (!math::isfinite(u_face) || !Kokkos::isfinite(sx) || !Kokkos::isfinite(sy) || !Kokkos::isfinite(sz)) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        u_x(c.extended_index) = sx;
        u_y(c.extended_index) = sy;
        u_z(c.extended_index) = sz;
    }
};

/// @brief Adds `V_P * body_force(cell)` to the three delta-form momentum residuals.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Volumes Readable rank-one cell volume view.
/// @tparam Rx Writable rank-one x-momentum residual view.
/// @tparam Ry Writable rank-one y-momentum residual view.
/// @tparam Rz Writable rank-one z-momentum residual view.
/// @tparam Source Device-callable returning `math::Vector3<...>` body force per unit volume.
/// @tparam Flags Writable device flags for `SolverDiagnosticGroup`.
template<class Real, class Volumes, class Rx, class Ry, class Rz, class Source, class Flags>
struct AddMomentumBodyForceKernel {
    Volumes volumes; ///< Owned cell volumes.
    Rx r_x;          ///< x-momentum residual view.
    Ry r_y;          ///< y-momentum residual view.
    Rz r_z;          ///< z-momentum residual view.
    Source source;   ///< Volumetric momentum source provider `f(cell)`.
    Flags flags;     ///< Batch diagnostics.

    /// @brief Increments all three component residuals for owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Value = typename Rx::non_const_value_type;
        const Real vol = static_cast<Real>(volumes(i));
        const auto f = math::cast<Real>(source(i));
        if (!Kokkos::isfinite(vol) || !(vol > Real{0}) || !math::isfinite(f)) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        const Value nx = r_x(i) + static_cast<Value>(vol * f.x);
        const Value ny = r_y(i) + static_cast<Value>(vol * f.y);
        const Value nz = r_z(i) + static_cast<Value>(vol * f.z);
        if (!Kokkos::isfinite(nx) || !Kokkos::isfinite(ny) || !Kokkos::isfinite(nz)) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        r_x(i) = nx;
        r_y(i) = ny;
        r_z(i) = nz;
    }
};

/// @brief Applies a delta-form linear solution `u_c <- u_c + du_c` on owned cells.
/// @tparam Real Floating-point arithmetic type.
/// @tparam Field Writable rank-one velocity component view.
/// @tparam Delta Readable rank-two linear solution view of shape `(n_own, 1)`.
/// @tparam Flags Writable device flags for `SolverDiagnosticGroup`.
template<class Real, class Field, class Delta, class Flags>
struct AddDeltaUpdateKernel {
    Field field; ///< Owned velocity component updated in place.
    Delta delta; ///< Delta solution column from `linalg::Solver`.
    Flags flags; ///< Batch diagnostics.

    /// @brief Updates owned cell `i`.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Storage = typename Field::non_const_value_type;
        const Real updated = static_cast<Real>(field(i)) + static_cast<Real>(delta(i, 0));
        const Storage stored = static_cast<Storage>(updated);
        if (!Kokkos::isfinite(updated) || !Kokkos::isfinite(stored)) {
            flags.set(SolverFlag::BadSystem);
            return;
        }
        field(i) = stored;
    }
};

/// @brief Zeroes `rhs(i, 0)` on the pinned owned cell without modifying matrix coefficients.
/// @tparam RhsView Writable rank-one owned-cell RHS view.
/// @tparam PinMask Readable rank-one integral pin mask.
template<class RhsView, class PinMask>
struct ZeroPinnedRhsKernel {
    RhsView rhs;      ///< Pressure-correction RHS updated in place.
    PinMask is_pinned; ///< Cell mask marking the pinned owned cell.

    /// @brief Zeroes `rhs(i)` when cell `i` is marked pinned.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        using Value = typename RhsView::non_const_value_type;
        if (is_pinned(i) != 0) rhs(i) = Value{0};
    }
};

/// @brief Reduction functor accumulating `sum(view(i)^2)` in `AccumulationReal`.
/// @tparam View Readable rank-one floating-point view.
template<class View>
struct SumSquaredKernel {
    View view; ///< Source array over `[0, n)`.

    /// @brief Adds the squared entry `i` into `sum`.
    /// @param i Local index.
    /// @param sum Running sum of squares.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, AccumulationReal& sum) const {
        const AccumulationReal v = static_cast<AccumulationReal>(view(i));
        sum += v * v;
    }
};

/// @brief Reduction functor accumulating `sum(view(i))` over `[begin, end)` in `AccumulationReal`.
/// @tparam View Readable rank-one floating-point view.
template<class View>
struct SumRangeKernel {
    View view; ///< Source array read over `[begin, end)`.

    /// @brief Adds entry `i` into `sum`.
    /// @param i Local index within `[begin, end)`.
    /// @param sum Running sum.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex i, AccumulationReal& sum) const {
        sum += static_cast<AccumulationReal>(view(static_cast<std::size_t>(i)));
    }
};

/// @brief Reduction functor accumulating `sum(|view(i)|)` over `[begin, end)` in `AccumulationReal`.
/// @tparam View Readable rank-one floating-point view.
template<class View>
struct SumAbsRangeKernel {
    View view; ///< Source array read over `[begin, end)`.

    /// @brief Adds `|view(i)|` into `sum`.
    /// @param i Local index within `[begin, end)`.
    /// @param sum Running absolute sum.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex i, AccumulationReal& sum) const {
        sum += Kokkos::abs(static_cast<AccumulationReal>(view(static_cast<std::size_t>(i))));
    }
};

/// @brief Overwrites `VelocityInlet` pressure boundary slots with linear extrapolation `p_O + dot(grad(p)_O, f - c_O)`.
/// @tparam Space Memory space of the borrowed boundary geometry.
/// @tparam Real Floating-point arithmetic type.
/// @tparam CondReal Scalar type configured on the physical boundary manager.
/// @tparam Condition Concrete physical condition stored on the active patch.
/// @tparam PressureView Writable extended rank-one pressure view.
/// @tparam GradP Device-callable cell pressure-gradient reader covering owned cells.
/// @tparam Flags Writable device flags for `SolverDiagnosticGroup`.
template<class Space, class Real, class CondReal, class Condition,
         class PressureView, class GradP, class Flags>
struct ExtrapolateInletPressureKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh boundary geometry.
    LocalIndex n_own;                       ///< Number of owned cells on this rank.
    PressureView pressure;                  ///< Extended scalar pressure field updated on inlet slots.
    GradP grad_p;                           ///< Cell pressure-gradient reader covering `[0, n_own)`.
    Flags flags;                            ///< Batch diagnostics.
    Real time;                              ///< Evaluation time.

    /// @brief Updates `pressure(c.extended_index)` on `VelocityInlet` faces only.
    /// @param face Local boundary face index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Numeric = boundary::physical::condition_type_t<std::remove_cvref_t<Condition>>;
        if constexpr (std::is_same_v<Numeric, boundary::physical::VelocityInlet<CondReal>>) {
            using Storage = typename PressureView::non_const_value_type;
            const auto c = geometry.template context<Real>(face, time);
            if (c.owner < 0 || c.owner >= n_own) {
                flags.set(SolverFlag::BadBoundary);
                return;
            }
            const std::size_t o = static_cast<std::size_t>(c.owner);
            const auto g = grad_p(o);
            const math::Vector3<Real> gp{
                static_cast<Real>(g[0]), static_cast<Real>(g[1]), static_cast<Real>(g[2])};
            const math::Vector3<Real> df{
                static_cast<Real>(geometry.face_x(static_cast<std::size_t>(face))) -
                    static_cast<Real>(geometry.cell_x(o)),
                static_cast<Real>(geometry.face_y(static_cast<std::size_t>(face))) -
                    static_cast<Real>(geometry.cell_y(o)),
                static_cast<Real>(geometry.face_z(static_cast<std::size_t>(face))) -
                    static_cast<Real>(geometry.cell_z(o))};
            const Real p_face = static_cast<Real>(pressure(o)) + gp.dot(df);
            const Storage stored = static_cast<Storage>(p_face);
            if (!Kokkos::isfinite(p_face) || !Kokkos::isfinite(stored)) {
                flags.set(SolverFlag::BadSystem);
                return;
            }
            pressure(c.extended_index) = stored;
        } else {
            (void)face;
        }
    }
};

} // namespace krona::solvers::incompressible::detail
