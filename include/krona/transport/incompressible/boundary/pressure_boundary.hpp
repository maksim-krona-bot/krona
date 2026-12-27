#pragma once

#include <krona/boundary/physical/manager.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/scalar/conditions.hpp>
#include <krona/mpi/error.hpp>
#include <krona/transport/incompressible/boundary/detail/common.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

namespace detail {

/// @brief Device provider that extracts the static pressure from a profiled `PressureOutlet`.
/// @tparam Real Floating-point type returned to the scalar boundary relation.
/// @tparam Condition Profiled wrapper around `boundary::physical::PressureOutlet<Real>`.
template<class Real, class Condition>
struct OutletPressureProfile {
    Condition condition; ///< Copied profiled outlet condition sampled at each boundary face.

    /// @brief Samples the prescribed outlet pressure at the given boundary face and time.
    /// @param c Boundary face context supplying coordinates and time.
    /// @return Static outlet pressure cast to `Real`.
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c) const {
        return static_cast<Real>(boundary::physical::sample_condition(condition, c).pressure);
    }
};

/// @brief Overwrites `VelocityInlet` pressure boundary slots with linear extrapolation `p_O + dot(grad(p)_O, f - c_O)`.
/// @tparam Space Memory space of the borrowed boundary geometry.
/// @tparam Real Floating-point arithmetic type.
/// @tparam PressureView Writable extended rank-one pressure view.
/// @tparam GradP Device-callable cell pressure-gradient reader covering owned cells.
/// @tparam Flags Writable device flags for `DiagnosticGroup`.
template<class Space, class Real, class PressureView, class GradP, class Flags>
struct ExtrapolateInletPressureKernel {
    boundary::GeometryView<Space> geometry; ///< Borrowed mesh boundary geometry.
    LocalIndex n_own;                      ///< Number of owned cells on this rank.
    PressureView pressure;                 ///< Extended scalar pressure field updated on inlet slots.
    GradP grad_p;                          ///< Cell pressure-gradient reader covering `[0, n_own)`.
    Flags flags;                           ///< Batch diagnostics.
    Real time;                             ///< Evaluation time.

    /// @brief Updates `pressure(c.extended_index)` on `VelocityInlet` faces only.
    /// @param face Local boundary face index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        using Storage = typename PressureView::non_const_value_type;
        const auto c = geometry.template context<Real>(face, time);
        if (c.owner < 0 || c.owner >= n_own) {
            flags.set(AssemblyFlag::BadBoundary);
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
            flags.set(AssemblyFlag::BadSystem);
            return;
        }
        pressure(c.extended_index) = stored;
    }
};

} // namespace detail

/// @brief Selects whether a pressure projection view represents static pressure `p` or correction `p'`.
enum class PressureField {
    Pressure,  ///< Maps `PressureOutlet` to `FixedValue{p_out}` (supports profiled outlets).
    Correction ///< Maps `PressureOutlet` to `FixedValue{0}` for the pressure-correction Poisson solve.
};

/// @brief Lightweight scalar boundary view over `boundary::physical::Manager` compatible with `DiffusionOperator`.
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
/// @tparam Field `PressureField::Pressure` for `p`, or `PressureField::Correction` for `p'`.
/// @details Exposes `geometry_view()` and `for_each_patch()`. `PressureOutlet` projects to a Dirichlet
/// `FixedValue` condition (zero for `p'`, prescribed outlet pressure for `p`), and every other built-in
/// incompressible condition projects to `NormalGradient{0}`. Compressible-only conditions fail loudly.
template<class Manager, PressureField Field = PressureField::Correction>
class PressureProjectionView {
public:
    using manager_type = Manager;                           ///< Borrowed physical boundary manager type.
    using memory_space = typename Manager::memory_space;    ///< Memory space of the borrowed geometry view.
    using real_type = detail::boundary_real_t<Manager>;     ///< Scalar type of the projected boundary conditions.
    static constexpr PressureField field = Field;           ///< Projected field selector (`Pressure` or `Correction`).

    /// @brief Borrows a physical boundary manager without copying its patch bindings.
    /// @param manager Finalized physical boundary manager lvalue that must outlive this view and its submissions.
    explicit PressureProjectionView(const Manager& manager) : manager_(&manager) {}
    PressureProjectionView(const Manager&&) = delete;

    /// @brief Returns the mesh boundary geometry view shared with the physical manager.
    /// @return Borrowed `boundary::GeometryView<memory_space>`.
    [[nodiscard]] boundary::GeometryView<memory_space> geometry_view() const noexcept {
        return manager_->geometry_view();
    }

    /// @brief Returns the patch catalog borrowed from the physical manager.
    /// @return Read-only reference to the `boundary::PatchCatalog`.
    [[nodiscard]] const boundary::PatchCatalog& catalog() const noexcept {
        return manager_->catalog();
    }

    /// @brief Returns the execution instance owned by the manager's layout.
    /// @return Read-only reference to the execution space instance.
    [[nodiscard]] const auto& execution_space() const noexcept {
        return manager_->execution_space();
    }

    /// @brief Returns the number of owned cells on this rank.
    /// @return Owned cell count from the underlying boundary layout.
    [[nodiscard]] std::size_t owned_cells() const noexcept {
        return manager_->layout().owned_cells();
    }

    /// @brief Returns the required extended field size (owned cells, ghosts, and boundary faces).
    /// @return Minimum extent for extended scalar fields.
    [[nodiscard]] std::size_t required_field_size() const noexcept {
        return manager_->required_field_size();
    }

    /// @brief Reports whether the underlying physical boundary manager has been finalized.
    /// @return True when the underlying manager is finalized.
    [[nodiscard]] bool finalized() const noexcept {
        return manager_->finalized();
    }

    /// @brief Visits each nonempty local patch with its projected scalar boundary condition.
    /// @tparam Visitor Host callable accepting `(boundary::PatchRange, scalar_condition)`.
    /// @param visitor Callback invoked once per nonempty local patch.
    template<class Visitor>
    void for_each_patch(Visitor&& visitor) const {
        manager_->for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using Condition = std::remove_cvref_t<decltype(condition)>;
            using Numeric = boundary::physical::condition_type_t<Condition>;
            if constexpr (std::is_same_v<Numeric, boundary::physical::PressureOutlet<real_type>>) {
                if constexpr (Field == PressureField::Correction) {
                    visitor(range, boundary::scalar::FixedValue<real_type>{real_type{0}});
                } else if constexpr (boundary::physical::is_profiled<Condition>) {
                    using Profile = detail::OutletPressureProfile<real_type, Condition>;
                    visitor(range, boundary::scalar::FixedValue<real_type, Profile>{Profile{condition}});
                } else {
                    visitor(range, boundary::scalar::FixedValue<real_type>{condition.pressure});
                }
            } else if constexpr (detail::is_neumann_pressure_condition<Numeric, real_type>) {
                visitor(range, boundary::scalar::NormalGradient<real_type>{real_type{0}});
            } else {
                mpi::fatal("Incompressible boundary: unsupported condition for pressure projection");
            }
        });
    }

private:
    const Manager* manager_; ///< Borrowed physical boundary manager.
};

/// @brief Creates a scalar projection view for static pressure `p` (`PressureOutlet -> FixedValue{p_out}`).
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
/// @param manager Physical boundary manager lvalue that must outlive the returned view.
/// @return `PressureProjectionView<Manager, PressureField::Pressure>` borrowing `manager`.
template<class Manager>
[[nodiscard]] PressureProjectionView<Manager, PressureField::Pressure>
pressure_boundary_view(const Manager& manager) {
    return PressureProjectionView<Manager, PressureField::Pressure>(manager);
}

/// @brief Disallows binding a pressure projection view to a temporary or const-rvalue manager.
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
template<class Manager>
PressureProjectionView<Manager, PressureField::Pressure>
pressure_boundary_view(const Manager&&) = delete;

/// @brief Creates a scalar projection view for pressure correction `p'` (`PressureOutlet -> FixedValue{0}`).
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
/// @param manager Physical boundary manager lvalue that must outlive the returned view.
/// @return `PressureProjectionView<Manager, PressureField::Correction>` borrowing `manager`.
template<class Manager>
[[nodiscard]] PressureProjectionView<Manager, PressureField::Correction>
pressure_correction_boundary_view(const Manager& manager) {
    return PressureProjectionView<Manager, PressureField::Correction>(manager);
}

/// @brief Disallows binding a pressure-correction projection view to a temporary or const-rvalue manager.
/// @tparam Manager Instantiation of `boundary::physical::Manager`.
template<class Manager>
PressureProjectionView<Manager, PressureField::Correction>
pressure_correction_boundary_view(const Manager&&) = delete;

/// @brief Linearly extrapolates static pressure on velocity-inlet faces.
/// @tparam Boundary Finalized physical boundary manager for the pressure field.
/// @tparam PressureView Writable extended scalar pressure view.
/// @tparam GradP Cell pressure-gradient reader covering owned cells.
/// @tparam Status Open diagnostic batch registering `DiagnosticGroup`.
/// @param boundary Physical boundary manager that identifies all velocity inlets.
/// @param pressure Pressure field with current cell values and writable face slots.
/// @param grad_p Cell pressure gradient used for the extrapolation.
/// @param status Diagnostic batch on the same execution instance as the boundary manager.
/// @param time Physical evaluation time.
template<class Boundary, class PressureView, class GradP, class Status>
void extrapolate_inlet_pressure_async(
    const Boundary& boundary, PressureView pressure, GradP grad_p, Status& status,
    std::type_identity_t<detail::boundary_real_t<Boundary>> time = 0) {
    using Exec = typename Status::execution_space;
    using Space = typename Boundary::memory_space;
    using Real = detail::boundary_real_t<Boundary>;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;

    mpi::guarded([&] {
        const auto& exec = status.execution_space_instance();
        mpi::require(boundary.execution_space() == exec,
                     "Incompressible pressure boundary: boundary execution instance mismatch");
        mpi::require(std::isfinite(time), "Incompressible pressure boundary: time must be finite");
        transport::detail::validate_output<Exec>(pressure, boundary.required_field_size());
        const auto owned = boundary.layout().owned_cells();
        detail::validate_gradients<Exec>(grad_p, owned);

        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        const detail::ExtrapolateInletPressureKernel<Space, Real, PressureView, GradP, decltype(flags)> kernel{
            boundary.geometry_view(), static_cast<LocalIndex>(owned), pressure, grad_p, flags, time};

        // Plain and profiled velocity inlets share the same device kernel.
        const auto launch = [&](boundary::PatchRange range) {
            Kokkos::parallel_for("incompressible/extrapolate_inlet_pressure", Policy(exec, range.begin, range.end),
                                 kernel);
        };
        boundary.for_each_patch([&](boundary::PatchRange range, const auto& condition) {
            using C = std::remove_cvref_t<decltype(condition)>;
            if constexpr (std::is_same_v<boundary::physical::condition_type_t<C>, boundary::physical::VelocityInlet<Real>>) {
                launch(range);
            }
        });
    });
}

} // namespace krona::transport::incompressible