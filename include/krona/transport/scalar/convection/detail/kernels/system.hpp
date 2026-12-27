#pragma once

#include <krona/transport/detail/checked_add.hpp>
#include <krona/boundary/geometry_view.hpp>
#include <krona/transport/scalar/convection/detail/integration.hpp>
#include <krona/transport/scalar/convection/detail/stencil_data.hpp>

namespace krona::transport::scalar::convection::detail {

/// @brief Adds upwind matrix entries and the explicit reconstruction terms for one owned row.
/// @tparam AddRhs Include the explicit reconstruction term in the RHS.
/// @tparam Space Kokkos memory space of the mesh arrays.
/// @tparam Real Type used to evaluate and accumulate face terms.
/// @tparam Target Writable matrix and RHS slice with its face-entry map.
/// @tparam Flux Callable returning the signed mass rate integrated over a face.
/// @tparam Reconstruction Policy returning a face increment relative to the upwind cell value.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Rule Face integration policy selecting a single centroid evaluation or supplying quadrature points and weights.
template<bool AddRhs, class Space, class Real, class Target, class Flux, class Reconstruction, class Flags, class Rule>
struct AddRows {
    StencilData<Space> data;                ///< Borrowed geometry and cell-to-face incidence.
    Target target;                          ///< Writable matrix view and entry map, with RHS storage for system assembly.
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
        using Value = typename decltype(target.values)::non_const_value_type;
        Real diagonal = 0, rhs = 0;

        for (auto k = data.offsets(i); k < data.offsets(i + 1); ++k) {
            const auto face = data.faces(k);
            if (face < faces.begin || face >= faces.end) continue;

            const auto c = context<Real>(data, face, time);
            for_each_flux_point(quadrature, flux, c, flags, [&](const auto& sample, Real m, const auto& point) {
                if (m == Real{0} || !representable_flux<Value>(m, flags)) return;

                // The rate points out of the owner. Flip it for the neighbour's row.
                const bool owner = sample.owner == cell;
                const Real outward = owner ? m : -m;
                if (outward > Real{0}) {
                    diagonal += outward;
                } else {
                    const std::size_t f = static_cast<std::size_t>(face);
                    const auto entry = owner ? target.entries.owner_entries(f) : target.entries.neighbour_entries(f);
                    transport::detail::add_checked(target.values, entry, outward, flags);
                }

                // Keep the donor-cell matrix and move the reconstructed part to the RHS.
                if constexpr (AddRhs && reconstructed<Reconstruction>)
                    rhs -= outward * interior_increment<Real>(reconstruction, sample, m, flags, point);
            });
        }

        transport::detail::add_checked(target.values, target.entries.diagonal(i), diagonal, flags);
        if constexpr (AddRhs && reconstructed<Reconstruction>)
            transport::detail::add_checked(target.rhs, i, rhs, flags);
    }
};

/// @brief Adds a physical boundary face's contribution to its adjacent cell's system row.
/// @tparam AddRhs Include prescribed inflow and outflow reconstruction in the RHS.
/// @tparam Space Kokkos memory space of the mesh arrays.
/// @tparam Real Type used to evaluate and accumulate face terms.
/// @tparam Target Writable matrix and RHS slice with its face-entry map.
/// @tparam Condition Concrete scalar condition held by the boundary patch.
/// @tparam Flux Callable returning the signed mass rate integrated over a face.
/// @tparam Reconstruction Policy returning a face increment relative to the upwind cell value.
/// @tparam Inflow Callable supplying the scalar carried into the domain.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Rule Face integration policy selecting a single centroid evaluation or supplying quadrature points and weights.
template<bool AddRhs, class Space, class Real, class Target, class Condition, class Flux, class Reconstruction,
         class Inflow, class Flags, class Rule>
struct AddBoundary {
    boundary::GeometryView<Space> geometry; ///< Borrowed geometry used to build a boundary face context.
    Target target;                          ///< Writable matrix view and entry map, with RHS storage for system assembly.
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
            using Value = typename decltype(target.values)::non_const_value_type;
            if (m == Real{0} || !representable_flux<Value>(m, flags)) return;

            // Several boundary faces may update the same cell.
            const std::size_t i = static_cast<std::size_t>(sample.owner);
            if (m > Real{0}) {
                transport::detail::atomic_add_checked(target.values, target.entries.diagonal(i), m, flags);
                if constexpr (AddRhs && reconstructed<Reconstruction>)
                    transport::detail::atomic_add_checked(target.rhs, i,
                        -m * boundary_increment<Real>(reconstruction, sample, flags, point), flags);
            } else if constexpr (AddRhs) {
                transport::detail::atomic_add_checked(target.rhs, i,
                    -m * inflow_value<Real>(inflow, sample, condition, m, flags), flags);
            }
        });
    }
};

} // namespace krona::transport::scalar::convection::detail
