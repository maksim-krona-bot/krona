#pragma once

#include <krona/config.hpp>
#include <krona/math/vector3.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace krona::solvers::incompressible::detail {

/// @brief Zero-overhead default tag for zero volumetric momentum body force.
struct NoMomentumSource {};

/// @brief Zero-overhead default tag for projecting physical pressure BCs from the physical boundary manager.
struct DefaultPressureBoundary {};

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

} // namespace krona::solvers::incompressible::detail
