#pragma once

#include <krona/execution/types.hpp>
#include <krona/transport/transient/status.hpp>
#include <Kokkos_NumericTraits.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::transport::transient {

/// @brief Supplies the same cell multiplier for every owned cell.
/// @tparam Real Floating-point type of the stored mass.
template<class Real = ComputeReal>
struct UniformMass {
    Real value = 1; ///< Cell multiplier, e.g. integrated mass or volume.

    /// @brief Returns the prescribed mass for any owned cell.
    /// @param cell Local index of the owned cell, unused for a uniform multiplier.
    /// @return Constant multiplier `value`.
    KOKKOS_INLINE_FUNCTION Real operator()([[maybe_unused]] std::size_t cell) const { return value; }
};

/// @brief Reads a cell multiplier from an existing array of masses or volumes.
/// @tparam View Rank-one Kokkos view indexed by local cell ID, with at least one entry per owned cell.
template<class View>
struct CellMass {
    View values; ///< Cell multipliers accessible to the execution space.

    /// @brief Returns the multiplier of the selected owned cell.
    /// @param cell Local index of the owned cell.
    /// @return Multiplier stored at `values(cell)`.
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const { return values(cell); }
};

/// @brief Computes a cell's integrated mass as rho*V when it is read.
/// @tparam Volumes Rank-one Kokkos view of cell volumes.
/// @tparam Density Uniform density or rank-one Kokkos view of cell densities.
template<class Volumes, class Density>
struct DensityVolumeMass {
    Volumes volumes; ///< Cell volumes, with at least one entry per owned cell.
    Density density; ///< Density at the time level to which this provider belongs.

    /// @brief Multiplies density and volume in the requested arithmetic type.
    /// The transient operator passes the same computation type for the new time and accepted history.
    /// @tparam Real Floating-point type to which both factors are converted before multiplication.
    /// @param cell Local index of the owned cell.
    /// @return Integrated mass, or NaN if either factor is nonfinite or nonpositive.
    template<class Real = ComputeReal>
    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t cell) const {
        static_assert(std::is_floating_point_v<Real>);
        const Real rho = static_cast<Real>(density_at(cell));
        const Real volume = static_cast<Real>(volumes(cell));
        if (!Kokkos::isfinite(rho) || !(rho > Real{0}) ||
            !Kokkos::isfinite(volume) || !(volume > Real{0}))
            return Kokkos::quiet_NaN_v<Real>;
        return rho * volume;
    }

private:
    /// @brief Reads the uniform or cell-dependent density.
    /// @param cell Local index of the owned cell.
    /// @return Scalar density value for `cell`.
    KOKKOS_INLINE_FUNCTION auto density_at(std::size_t cell) const {
        if constexpr (std::is_arithmetic_v<Density>)
            return density;
        else
            return density(cell);
    }
};

namespace detail {

/// @brief Reads the result of a custom or array-backed mass provider in the operator's precision.
/// @tparam Real Arithmetic type of the transient operator.
/// @tparam Mass Device-callable provider of integrated mass.
/// @param mass Provider for the selected time level.
/// @param cell Local index of the owned cell.
/// @return Multiplier converted to `Real`.
template<class Real, class Mass>
KOKKOS_INLINE_FUNCTION Real mass_value(const Mass& mass, std::size_t cell) {
    return static_cast<Real>(mass(cell));
}

/// @brief Evaluates a density-volume product in the operator's precision.
/// @tparam Real Arithmetic type used to convert and multiply the factors.
/// @tparam Volumes View of cell volumes.
/// @tparam Density Uniform density or a cell density view.
/// @param mass Density-volume provider for the selected time level.
/// @param cell Local index of the owned cell.
/// @return `rho * volume` computed in `Real`, or quiet NaN if either factor is invalid.
template<class Real, class Volumes, class Density>
KOKKOS_INLINE_FUNCTION Real mass_value(const DensityVolumeMass<Volumes, Density>& mass, std::size_t cell) {
    return mass.template operator()<Real>(cell);
}

/// @brief Reads one mass and flags a nonfinite or nonpositive value for the host to report.
/// @tparam Real Arithmetic type of the transient operator.
/// @tparam Mass Device-callable provider of integrated mass.
/// @tparam Flags Writable view of the batch's diagnostic flags.
/// @param mass Provider for the time level being read.
/// @param cell Local index of the owned cell.
/// @param flags Device flags for the open assembly batch.
/// @return Validated positive multiplier in `Real`, or zero if `BadMass` was flagged.
template<class Real, class Mass, class Flags>
KOKKOS_INLINE_FUNCTION Real read_mass(const Mass& mass, std::size_t cell, Flags flags) {
    const Real value = mass_value<Real>(mass, cell);
    if (!Kokkos::isfinite(value) || !(value > Real{0})) {
        flags.set(Diagnostic::BadMass);
        return Real{0};
    }
    return value;
}

} // namespace detail

} // namespace krona::transport::transient
