#pragma once

#include <krona/math/vector3.hpp>
#include <krona/transport/incompressible/detail/assembly.hpp>
#include <krona/transport/incompressible/status.hpp>

#include <cmath>

namespace krona::transport::incompressible {

namespace detail {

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

} // namespace detail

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
        transport::detail::validate_output<Exec>(u_x, owned);
        transport::detail::validate_output<Exec>(u_y, owned);
        transport::detail::validate_output<Exec>(u_z, owned);
        transport::detail::validate_view<Exec>(d_p, owned);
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
        transport::detail::validate_output<Exec>(pressure, owned);
        transport::detail::validate_view<Exec>(p_prime, owned);
        if (owned == 0) return;

        const auto& exec = status.execution_space_instance();
        const auto flags = status.template device_flags<DiagnosticGroup>(exec);
        Kokkos::parallel_for("incompressible/update_pressure", Range(exec, 0, owned),
            detail::UpdatePressureKernel<Real, PView, PPrimeView, Flags>{
                pressure, p_prime, alpha_p, flags});
    });
}

} // namespace krona::transport::incompressible
