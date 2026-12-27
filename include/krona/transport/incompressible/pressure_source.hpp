#pragma once

#include <krona/mpi/error.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/balance/source.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible {

/// @brief Supplies one negated Cartesian component of the cell pressure gradient for `SourceOperator`.
/// @tparam GradP Device-callable taking a `std::size_t` owned cell ID and returning a 3-component vector
///               supporting `operator[]` (for example `numerics::gradient::CellGradients`).
/// @tparam Real Floating-point type returned to `SourceOperator`.
template<class GradP, class Real = ComputeReal>
struct PressureGradientSource {
    static_assert(std::is_floating_point_v<Real>);

    GradP grad_p;              ///< Cell pressure-gradient reader indexed by owned cell ID.
    std::size_t component = 0; ///< Cartesian momentum component index (`0` = x, `1` = y, `2` = z).

    /// @brief Evaluates `-(grad p)_c` at the given owned cell.
    /// @param cell Local index of the owned cell.
    /// @return Negated pressure-gradient component cast to `Real`.
    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t cell) const {
        KOKKOS_ASSERT(component < 3);
        return -static_cast<Real>(grad_p(cell)[component]);
    }
};

/// @brief Builds a `PressureGradientSource` provider for one Cartesian momentum component.
/// @tparam Real Floating-point type returned to `SourceOperator`.
/// @tparam GradP Device-callable returning the 3-component cell pressure gradient.
/// @param component Cartesian momentum component index (`0` = x, `1` = y, `2` = z).
/// @param grad_p Cell pressure-gradient reader covering all owned cells.
/// @return `PressureGradientSource<GradP, Real>` for the requested component.
template<class Real = ComputeReal, class GradP>
[[nodiscard]] PressureGradientSource<GradP, Real> pressure_gradient_source(std::size_t component, GradP grad_p) {
    mpi::require(component < 3, "Incompressible pressure source: component index must be 0, 1, or 2");
    return {grad_p, component};
}

namespace detail {

/// @brief Returns all three negated pressure-gradient components from a single cell read.
/// @tparam Real Arithmetic type of the source operator.
/// @tparam GradP Device reader of the three pressure-gradient components.
template<class Real, class GradP>
struct PressureForce {
    GradP gradient; ///< Borrowed pressure-gradient reader.

    /// @brief Evaluates the pressure force per unit volume.
    /// @param cell Owned cell index.
    /// @return Negated gradient in Cartesian order.
    KOKKOS_INLINE_FUNCTION Kokkos::Array<Real, 3> operator()(std::size_t cell) const {
        const auto g = gradient(cell);
        return {-static_cast<Real>(g[0]), -static_cast<Real>(g[1]), -static_cast<Real>(g[2])};
    }
};

} // namespace detail

/// @brief Adds `-V_P * grad(p)_P` for all three Cartesian momentum components via `SourceOperator`.
/// @tparam Exec Kokkos execution space bound to `source_op` and `status`.
/// @tparam Real Floating-point type used by `source_op` to multiply source density by cell volume.
/// @tparam RhsX Writable rank-one RHS or residual view for the x-momentum equation (owned cells).
/// @tparam RhsY Writable rank-one RHS or residual view for the y-momentum equation (owned cells).
/// @tparam RhsZ Writable rank-one RHS or residual view for the z-momentum equation (owned cells).
/// @tparam GradP Device-callable returning the 3-component cell pressure gradient for an owned cell ID.
/// @tparam Status Diagnostic status registering `transport::balance::DiagnosticGroup`.
/// @param source_op Scalar volume source operator borrowing the mesh cell volumes.
/// @param rhs_x Initialized owned-cell RHS or residual view for x-momentum (incremented).
/// @param rhs_y Initialized owned-cell RHS or residual view for y-momentum (incremented).
/// @param rhs_z Initialized owned-cell RHS or residual view for z-momentum (incremented).
/// @param grad_p Cell pressure-gradient reader covering owned cells; must not alias the RHS views.
/// @param status Open diagnostic batch registering `transport::balance::DiagnosticGroup`.
/// @details Uses cell-centered pressure gradients to match the Rhie-Chow face pressure-gradient term.
/// Invalid nonfinite gradients flag `transport::balance::detail::BadSource`; invalid cell volumes or
/// overflowing updates flag `transport::balance::detail::BadSystem`.
template<class Exec, class Real, class RhsX, class RhsY, class RhsZ, class GradP, class Status>
void add_pressure_source_async(const transport::balance::SourceOperator<Exec, Real>& source_op,
                               RhsX rhs_x, RhsY rhs_y, RhsZ rhs_z,
                               GradP grad_p, Status& status) {
    mpi::guarded([&] {
        const auto owned = rhs_x.extent(0);
        mpi::require(rhs_y.extent(0) == owned && rhs_z.extent(0) == owned,
                     "Incompressible pressure source: RHS component extents must match");
        detail::validate_gradients<Exec>(grad_p, owned);
        source_op.add_components_async(fields::pack(rhs_x, rhs_y, rhs_z), status,
                                       detail::PressureForce<Real, GradP>{grad_p});
    });
}

} // namespace krona::transport::incompressible
