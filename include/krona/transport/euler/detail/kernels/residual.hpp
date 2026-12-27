#pragma once

#include <krona/boundary/geometry_view.hpp>
#include <krona/numerics/reconstruction/limiter_types.hpp>
#include <krona/transport/assembly/detail/accumulate.hpp>
#include <krona/transport/compressible/detail/assembly_output.hpp>
#include <krona/transport/detail/point_context.hpp>
#include <krona/transport/euler/detail/face_physics.hpp>
#include <krona/transport/face_range.hpp>

#include <type_traits>

namespace krona::transport::euler {

/// @brief Selects the single centroid evaluation used by the default residual.
struct CentroidIntegration {};

namespace detail {

/// @brief Gathers inner-face fluxes into a single owned residual row.
/// @tparam Space Memory space of the mesh arrays.
/// @tparam R Scalar used for flux calculations by the operator.
/// @tparam A Scalar used to integrate and sum fluxes.
/// @tparam Output Writable pack in mass, momentum and energy order.
/// @tparam Physics Bound reconstruction, state conversion and flux solver.
/// @tparam Rule CentroidIntegration or prepared quadrature indexed by local face.
template<class Space, class R, class A, class Output, class Physics, class Rule>
struct InnerResidualRows {
    StencilData<Space> data;                ///< Borrowed mesh connectivity, normals, and face areas.
    Output output;                          ///< Initialized owned conservative residual pack to increment.
    Physics physics;                        ///< Trace, state conversion, Riemann solver, and diagnostics.
    FaceRange range;                        ///< Half-open local inner-face interval.
    [[no_unique_address]] Rule quadrature;  ///< `CentroidIntegration` or prepared face quadrature rule.

    /// @brief Accumulates the negative outward inner-face fluxes for one owned cell row.
    /// @param cell Local index of the owned cell row.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const auto current = physics.base(cell);
        if (!state_valid(current.state)) {
            physics.flags.set(BadState);
            return;
        }

        Kokkos::Array<A, 5> sum{};
        for (auto k = data.offsets(cell); k < data.offsets(cell + 1); ++k) {
            const auto face = data.faces(k);
            if (face < range.begin || face >= range.end) continue;

            const std::size_t f = static_cast<std::size_t>(face);
            if constexpr (std::is_same_v<Rule, CentroidIntegration>) {
                const auto flux = physics.inner(data, f, cell, current);
                if (!flux.valid()) continue;

                // Flux points from owner to neighbour. The residual subtracts outward flux.
                const A sign = data.owner(f) == static_cast<LocalIndex>(cell) ? A{-1} : A{1};
                compressible::detail::accumulate_flux(sum, flux.flux, sign * static_cast<A>(data.area(f)));
            } else {
                const auto bases = physics.inner_bases(data, f, cell, current);
                if (!physics.valid_inner_bases(bases.left, bases.right)) continue;

                const A sign = data.owner(f) == static_cast<LocalIndex>(cell) ? A{-1} : A{1};

                const auto count = quadrature.point_count(f);
                for (std::size_t slot = 0; slot < count; ++slot) {
                    const auto sample = quadrature.point(f, slot);
                    const numerics::reconstruction::FacePoint<> point{f, sample.offset, slot};
                    const auto flux = physics.inner_flux(data, f, point, bases.left, bases.right);
                    if (flux.valid())
                        compressible::detail::accumulate_flux(sum, flux.flux, sign * static_cast<A>(sample.weight));
                }
            }
        }
        if (!assembly::detail::add_row(output, cell, sum)) physics.flags.set(BadOutput);
    }
};

/// @brief Adds the flux of one exterior boundary face to its owner.
/// @tparam Space Memory space of the geometry.
/// @tparam R Scalar used for the face context and flux.
/// @tparam A Scalar used to integrate flux over the area.
/// @tparam Output Writable pack in mass, momentum and energy order.
/// @tparam Physics Bound reconstruction, state conversion and flux solver.
/// @tparam Model Physical boundary model.
/// @tparam Condition Condition shared by the patch.
/// @tparam Closure Policy that supplies the exterior state.
/// @tparam Rule CentroidIntegration or prepared quadrature indexed by local face.
template<class Space, class R, class A, class Output, class Physics, class Model, class Condition, class Closure,
         class Rule>
struct BoundaryResidualFaces {
    boundary::GeometryView<Space> geometry;    ///< Borrowed geometry for boundary face contexts.
    Output output;                             ///< Initialized owned conservative residual pack to increment.
    Physics physics;                           ///< Trace, state conversion, Riemann solver, and diagnostics.
    Model model;                               ///< Physical boundary model active on this patch.
    Condition condition;                       ///< Boundary condition assigned to this patch.
    Closure closure;                           ///< Exterior-state closure policy.
    numerics::reconstruction::CellRange cells; ///< Owned-cell filter; only faces with owners here contribute.
    R time;                                    ///< Evaluation time for boundary profiles.
    [[no_unique_address]] Rule quadrature;     ///< `CentroidIntegration` or prepared face quadrature rule.

    /// @brief Atomically subtracts one boundary face's outward flux from its owner row.
    /// @param face Local index of a face on this boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<R>(face, time);
        const std::size_t cell = static_cast<std::size_t>(c.owner);
        if (cell < cells.begin || cell >= cells.end) return;

        const auto current = physics.base(cell);
        if (!state_valid(current.state)) {
            physics.flags.set(BadState);
            return;
        }

        Kokkos::Array<A, 5> contribution{};
        const std::size_t f = static_cast<std::size_t>(face);
        if constexpr (std::is_same_v<Rule, CentroidIntegration>) {
            const auto flux = physics.boundary_flux(c, condition, model, closure, current, f);
            if (!flux.valid()) return;
            compressible::detail::accumulate_flux(contribution, flux.flux, -static_cast<A>(geometry.face_area(f)));
        } else {
            const auto count = quadrature.point_count(f);
            for (std::size_t slot = 0; slot < count; ++slot) {
                const auto sample = quadrature.point(f, slot);
                const numerics::reconstruction::FacePoint<> point{f, sample.offset, slot};
                const auto context = transport::detail::point_context(c, sample);
                const auto flux = physics.boundary_flux(context, condition, model, closure, current, point);
                if (flux.valid())
                    compressible::detail::accumulate_flux(contribution, flux.flux, -static_cast<A>(sample.weight));
            }
        }
        // Two faces can share an owner and write the same residual component.
        for (std::size_t k = 0; k < contribution.size(); ++k)
            if (!assembly::detail::atomic_add(&output(cell, k), contribution[k])) physics.flags.set(BadOutput);
    }
};

} // namespace detail
} // namespace krona::transport::euler
