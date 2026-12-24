#pragma once

#include <krona/transport/scalar/detail/checked_add.hpp>
#include <krona/transport/scalar/diffusion/face_flux.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>
#include <krona/boundary/geometry_view.hpp>

namespace krona::transport::scalar::diffusion::detail {

/// @brief Adds only the explicit interior correction to an initialized owned RHS/residual prefix.
/// @tparam Space Kokkos memory space of the input and output views.
/// @tparam Real Floating-point type used for the face fluxes.
/// @tparam Output Writable rank-one output view indexed by owned cell.
/// @tparam Law Diffusion law containing the face coefficient provider.
/// @tparam Correction Policy supplying the gradient correction or NoCorrection.
/// @tparam Flags Writable device view of assembly diagnostics.
template<class Space, class Real, class Output, class Law, class Correction, class Flags>
struct CorrectionRows {
    StencilData<Space> data; ///< Borrowed geometry and cell-to-face incidence.
    Output output;           ///< Initialized owned-cell right-hand side to increment.
    Law law;                 ///< Diffusion law providing the face coefficient and outward flux.
    Correction correction;   ///< Policy projecting gradients for explicit face corrections.
    Flags flags;             ///< Device diagnostics for the open assembly batch.
    Real time;               ///< Evaluation time for the face and boundary providers.
    FaceRange range;         ///< Local face interval contributing to this row.

    /// @brief Adds the explicit right-hand-side correction contributions to the owned row.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        Real value = 0;
        const std::size_t i = static_cast<std::size_t>(cell);
        for (auto k = data.offsets(i); k < data.offsets(i+1); ++k) {
            const auto face = data.faces(k);
            if (face < range.begin || face >= range.end) continue;
            const auto flux = interior_flux<Real>(data, face, law, correction, flags, time);
            value += data.face_owner(static_cast<std::size_t>(face)) == cell ? -flux.constant : flux.constant;
        }
        scalar::detail::add_checked(output, i, value, flags);
    }
};

/// @brief Adds the change in the boundary flux caused by the explicit correction.
/// @tparam Space Kokkos memory space of the input and output views.
/// @tparam Real Floating-point type used for the face fluxes.
/// @tparam Output Writable rank-one output view indexed by owned cell.
/// @tparam Condition Scalar boundary condition applied to this patch.
/// @tparam Law Diffusion law containing the face coefficient provider.
/// @tparam Correction Policy supplying the gradient correction or NoCorrection.
/// @tparam Flags Writable device view of assembly diagnostics.
template<class Space, class Real, class Output, class Condition, class Law, class Correction, class Flags>
struct CorrectionBoundary {
    boundary::GeometryView<Space> geometry; ///< Borrowed geometry used to build a boundary face context.
    Output output;                          ///< Initialized owned-cell right-hand side to increment.
    Condition condition;                    ///< Scalar boundary condition for the active patch.
    Law law;                                ///< Diffusion law providing the face coefficient and outward flux.
    Correction correction;                  ///< Policy projecting gradients for explicit face corrections.
    Flags flags;                            ///< Device diagnostics for the open assembly batch.
    Real time;                              ///< Evaluation time for the face and boundary providers.

    /// @brief Adds this boundary face's explicit right-hand-side correction contribution to its owner row.
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        const auto flux = boundary_flux<true>(c, condition, law, correction, flags);
        scalar::detail::atomic_add_checked(output, static_cast<std::size_t>(c.owner), -flux.constant, flags);
    }
};

} // namespace krona::transport::scalar::diffusion::detail
