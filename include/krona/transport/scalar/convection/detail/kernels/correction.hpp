#pragma once

#include <krona/transport/scalar/detail/checked_add.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/transport/scalar/convection/detail/integration.hpp>
#include <krona/transport/scalar/convection/detail/stencil_data.hpp>

namespace krona::transport::scalar::convection::detail {

/// @brief Adds the reconstructed part of the inner fluxes to a frozen upwind RHS.
/// @tparam Space Kokkos memory space of the mesh arrays.
/// @tparam Real Type used to evaluate and accumulate face terms.
/// @tparam Output Writable rank-one view of the owned cell entries to increment.
/// @tparam Flux Callable returning the signed mass rate integrated over a face.
/// @tparam Reconstruction Policy returning a face increment relative to the upwind cell value.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Rule Face integration policy selecting a single centroid evaluation or supplying quadrature points and weights.
template<class Space, class Real, class Output, class Flux, class Reconstruction, class Flags, class Rule>
struct CorrectionRows {
    StencilData<Space> data;                ///< Borrowed geometry and cell-to-face incidence.
    Output output;                          ///< Initialized owned-cell right-hand side to increment.
    Flux flux;                              ///< Provider of the mass flux in the owner-outward orientation.
    Reconstruction reconstruction;          ///< Policy that computes a donor-side face increment.
    Flags flags;                            ///< Device diagnostics for the open assembly batch.
    Real time;                              ///< Evaluation time for the face and boundary providers.
    FaceRange faces;                        ///< Local face interval contributing to this row.
    [[no_unique_address]] Rule quadrature;  ///< Face points and weights, or the centroid rule.

    /// @brief Computes the terms seen by this owned cell.
    /// @param cell Local index of the cell.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        const std::size_t i = static_cast<std::size_t>(cell);
        Real rhs = 0;

        for (auto k = data.offsets(i); k < data.offsets(i + 1); ++k) {
            const auto face = data.faces(k);
            if (face < faces.begin || face >= faces.end)
                continue;

            const auto c = context<Real>(data, face, time);
            for_each_flux_point(quadrature, flux, c, flags, [&](const auto& sample, Real m, const auto& point) {
                if (m == Real{0}) return;
                const Real outward = sample.owner == cell ? m : -m;
                rhs -= outward * interior_increment<Real>(reconstruction, sample, m, flags, point);
            });
        }

        scalar::detail::add_checked(output, i, rhs, flags);
    }
};

/// @brief Adds the change in outflow caused by reconstructing the cell-side trace.
/// @tparam Space Kokkos memory space of the mesh arrays.
/// @tparam Real Type used to evaluate and accumulate face terms.
/// @tparam Output Writable rank-one view of the owned cell entries to increment.
/// @tparam Flux Callable returning the signed mass rate integrated over a face.
/// @tparam Reconstruction Policy returning a face increment relative to the upwind cell value.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Rule Face integration policy selecting a single centroid evaluation or supplying quadrature points and weights.
template<class Space, class Real, class Output, class Flux, class Reconstruction, class Flags, class Rule>
struct CorrectionBoundary {
    boundary::GeometryView<Space> geometry; ///< Borrowed geometry used to build a boundary face context.
    Output output;                          ///< Initialized owned-cell right-hand side to increment.
    Flux flux;                              ///< Provider of the mass flux in the owner-outward orientation.
    Reconstruction reconstruction;          ///< Policy that computes a donor-side face increment.
    Flags flags;                            ///< Device diagnostics for the open assembly batch.
    Real time;                              ///< Evaluation time for the face and boundary providers.
    [[no_unique_address]] Rule quadrature;  ///< Face points and weights, or the centroid rule.

    /// @brief Updates the adjacent cell's entries.
    /// @param face Local index of a face on this patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        for_each_flux_point(quadrature, flux, c, flags, [&](const auto& sample, Real m, const auto& point) {
            // Prescribed inflow is already part of the base RHS.
            if (m > Real{0})
                scalar::detail::atomic_add_checked(output, static_cast<std::size_t>(sample.owner),
                    -m * boundary_increment<Real>(reconstruction, sample, flags, point), flags);
        });
    }
};

} // namespace krona::transport::scalar::convection::detail
