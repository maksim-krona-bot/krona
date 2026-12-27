#pragma once

#include <krona/transport/scalar/diffusion/face_flux.hpp>
#include <krona/transport/scalar/diffusion/validate_coefficient.hpp>

namespace krona::transport::incompressible {

/// @brief Face diffusivity provider evaluating `rho_f * d_bar_f` with arithmetic interpolation of `d_P`.
/// @tparam Density Device-callable returning positive face density `rho_f` on interior and boundary contexts.
/// @tparam DView Readable rank-one view holding `d_P = V_P / a_P_eff` (owned plus MPI ghosts).
/// @details Share this provider between the pressure-correction `DiffusionOperator` and
/// `correct_face_fluxes_async()` so discrete continuity holds exactly after flux correction.
template<class Density, class DView>
struct PressureDiffusivity {
    Density density;                                                                   ///< Positive face density provider `rho_f`.
    transport::InterpolatedCellCoefficient<DView, transport::ArithmeticCoefficient> d; ///< Arithmetic interpolator for `d_P`.

    /// @brief Checks the density provider and every cell read by the momentum interpolator.
    /// @tparam Exec Execution space used to sample both coefficients.
    /// @tparam Space Memory space of the borrowed mesh.
    /// @param mesh Mesh supplying face and cell counts including MPI ghosts.
    template<class Exec, class Space>
    void validate(const mesh::device::MeshView<Space>& mesh) const {
        scalar::diffusion::validate_face_coefficient<Exec>(mesh, density);
        scalar::diffusion::validate_face_coefficient<Exec>(mesh, d);
    }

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

} // namespace krona::transport::incompressible

namespace krona::transport::scalar::diffusion {

/// @brief Marks `PressureDiffusivity` as requiring a valid geometric owner weight on interior faces.
/// @tparam Density Face density provider type.
/// @tparam DView Cell `d_P` view type.
template<class Density, class DView>
inline constexpr bool needs_geometric_weight<incompressible::PressureDiffusivity<Density, DView>> = true;

} // namespace krona::transport::scalar::diffusion
