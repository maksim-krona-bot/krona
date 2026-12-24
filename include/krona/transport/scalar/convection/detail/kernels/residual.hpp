#pragma once

#include <krona/transport/scalar/detail/checked_add.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/transport/scalar/convection/detail/integration.hpp>
#include <krona/transport/scalar/convection/detail/stencil_data.hpp>

namespace krona::transport::scalar::convection::detail {

/// @brief Evaluates the negative outward scalar flux from inner faces of one owned cell.
/// @tparam Space Kokkos memory space of the mesh arrays.
/// @tparam Real Type used to evaluate and accumulate face terms.
/// @tparam Field Rank-one view of the scalar at cell centres.
/// @tparam Output Writable rank-one view of the owned cell entries to increment.
/// @tparam Flux Callable returning the signed mass rate integrated over a face.
/// @tparam Reconstruction Policy returning a face increment relative to the upwind cell value.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Rule Face integration policy selecting a single centroid evaluation or supplying quadrature points and weights.
template<class Space, class Real, class Field, class Output, class Flux, class Reconstruction, class Flags, class Rule>
struct ResidualRows {
    StencilData<Space> data;                ///< Borrowed geometry and cell-to-face incidence.
    Field field;                            ///< Scalar cell values in local mesh order.
    Output output;                          ///< Initialized owned-cell residual to increment.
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
        Real residual = 0;

        for (auto k = data.offsets(i); k < data.offsets(i + 1); ++k) {
            const auto face = data.faces(k);
            if (face < faces.begin || face >= faces.end)
                continue;

            const auto c = context<Real>(data, face, time);
            for_each_flux_point(quadrature, flux, c, flags, [&](const auto& sample, Real m, const auto& point) {
                if (m == Real{0}) return;

                // Both adjacent cells use the same donor and opposite outward rates.
                const auto donor = m > Real{0} ? sample.owner : sample.neighbour;
                const Real value = static_cast<Real>(field(static_cast<std::size_t>(donor))) +
                    interior_increment<Real>(reconstruction, sample, m, flags, point);
                const Real outward = sample.owner == cell ? m : -m;
                residual -= outward * value;
            });
        }

        scalar::detail::add_checked(output, i, residual, flags);
    }
};

/// @brief Evaluates the negative outward scalar flux from one physical boundary face.
/// @tparam Space Kokkos memory space of the mesh arrays.
/// @tparam Real Type used to evaluate and accumulate face terms.
/// @tparam Field Rank-one view of the scalar at cell centres.
/// @tparam Output Writable rank-one view of the owned cell entries to increment.
/// @tparam Condition Concrete scalar condition held by the boundary patch.
/// @tparam Flux Callable returning the signed mass rate integrated over a face.
/// @tparam Reconstruction Policy returning a face increment relative to the upwind cell value.
/// @tparam Inflow Callable supplying the scalar carried into the domain.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Rule Face integration policy selecting a single centroid evaluation or supplying quadrature points and weights.
template<class Space, class Real, class Field, class Output, class Condition, class Flux, class Reconstruction,
         class Inflow, class Flags, class Rule>
struct ResidualBoundary {
    boundary::GeometryView<Space> geometry; ///< Borrowed geometry used to build a boundary face context.
    Field field;                            ///< Scalar cell values in local mesh order.
    Output output;                          ///< Initialized owned-cell residual to increment.
    Condition condition;                    ///< Scalar boundary condition for the active patch.
    Flux flux;                              ///< Provider of the mass flux in the owner-outward orientation.
    Reconstruction reconstruction;          ///< Policy that computes a donor-side face increment.
    Inflow inflow;                          ///< Provider of prescribed scalar values where mass enters the domain.
    Flags flags;                            ///< Device diagnostics for the open assembly batch.
    Real time;                              ///< Evaluation time for the face and boundary providers.
    [[no_unique_address]] Rule quadrature;  ///< Face points and weights, or the centroid rule.

    /// @brief Updates the adjacent cell's entries.
    /// @param face Local index of a face on this patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        for_each_flux_point(quadrature, flux, c, flags, [&](const auto& sample, Real m, const auto& point) {
            if (m == Real{0}) return;

            const std::size_t i = static_cast<std::size_t>(sample.owner);
            const Real value = m > Real{0}
                ? static_cast<Real>(field(i)) + boundary_increment<Real>(reconstruction, sample, flags, point)
                : inflow_value<Real>(inflow, sample, condition, m, flags);
            scalar::detail::atomic_add_checked(output, i, -m * value, flags);
        });
    }
};

} // namespace krona::transport::scalar::convection::detail
