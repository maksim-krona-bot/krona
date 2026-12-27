#pragma once

#include <krona/transport/detail/checked_add.hpp>
#include <krona/transport/scalar/diffusion/face_flux.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>
#include <krona/boundary/geometry_view.hpp>

namespace krona::transport::scalar::diffusion::detail {

/// @brief Adds inner-face matrix entries and optionally the explicit correction for one owned row.
/// @tparam AddRhs Include the explicit nonorthogonal correction in the RHS.
/// @tparam Space Kokkos memory space of the input and output views.
/// @tparam Real Floating-point type used for the face fluxes.
/// @tparam Target System slice with native entries and writable matrix/RHS views.
/// @tparam Law Diffusion law containing the face coefficient provider.
/// @tparam Correction Policy supplying the gradient correction or NoCorrection.
/// @tparam Flags Writable device view of assembly diagnostics.
template<bool AddRhs, class Space, class Real, class Target, class Law, class Correction, class Flags>
struct AddRows {
    StencilData<Space> data;    ///< Borrowed geometry and cell-to-face incidence.
    Target target;              ///< Writable matrix view and entry map, with RHS storage for system assembly.
    Law law;                    ///< Diffusion law providing the face coefficient and outward flux.
    Correction correction;      ///< Policy projecting gradients for explicit face corrections.
    Flags flags;                ///< Device diagnostics for the open assembly batch.
    Real time;                  ///< Evaluation time for the face and boundary providers.
    FaceRange range;            ///< Local face interval contributing to this row.

    /// @brief Adds the matrix and optional right-hand side contributions to the owned row.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const {
        const std::size_t i = static_cast<std::size_t>(cell);
        using Value = typename decltype(target.values)::non_const_value_type;
        Real diagonal = 0, explicit_rhs = 0;
        for (auto k = data.offsets(i); k < data.offsets(i+1); ++k) {
            const auto face = data.faces(k);
            if (face < range.begin || face >= range.end) continue;
            const auto flux = interior_flux<Real>(data, face, law, correction, flags, time);
            const Real a = flux.conductance;
            if (!(a > Real{0})) continue;
            if (!Kokkos::isfinite(static_cast<Value>(a)) || !(static_cast<Value>(a) > Value{0})) {
                flags.set(scalar::detail::BadSystem); continue;
            }
            const std::size_t f = static_cast<std::size_t>(face);
            const bool owner = data.face_owner(f) == cell;
            const auto entry = owner ? target.entries.owner_entries(f) : target.entries.neighbour_entries(f);
            // The shared conductance adds to the diagonal and subtracts from the opposite cell entry.
            transport::detail::add_checked(target.values, entry, -a, flags);
            diagonal += a;
            if constexpr (AddRhs && transport::detail::corrected<Correction>)
                explicit_rhs += owner ? -flux.constant : flux.constant;
        }
        transport::detail::add_checked(target.values, target.entries.diagonal(i), diagonal, flags);
        if constexpr (AddRhs && transport::detail::corrected<Correction>)
            transport::detail::add_checked(target.rhs, i, explicit_rhs, flags);
    }
};

/// @brief Adds a boundary face contribution to the owner diagonal and optionally to the RHS.
/// @tparam AddRhs Include the known boundary flux term in the RHS.
/// @tparam Space Kokkos memory space of the input and output views.
/// @tparam Real Floating-point type used for the face fluxes.
/// @tparam Target System slice with native entries and writable matrix/RHS views.
/// @tparam Condition Scalar boundary condition applied to this patch.
/// @tparam Law Diffusion law containing the face coefficient provider.
/// @tparam Correction Policy supplying the gradient correction or NoCorrection.
/// @tparam Flags Writable device view of assembly diagnostics.
template<bool AddRhs, class Space, class Real, class Target, class Condition, class Law, class Correction, class Flags>
struct AddBoundary {
    boundary::GeometryView<Space> geometry; ///< Borrowed geometry used to build a boundary face context.
    Target target;                          ///< Writable matrix view and entry map, with RHS storage for system assembly.
    Condition condition;                    ///< Scalar boundary condition for the active patch.
    Law law;                                ///< Diffusion law providing the face coefficient and outward flux.
    Correction correction;                  ///< Policy projecting gradients for explicit face corrections.
    Flags flags;                            ///< Device diagnostics for the open assembly batch.
    Real time;                              ///< Evaluation time for the face and boundary providers.

    /// @brief Adds this boundary face's matrix and optional right-hand side contribution to its owner row.
    /// @param face Local index of a face on the active boundary patch.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto c = geometry.template context<Real>(face, time);
        const auto flux = boundary_flux(c, condition, law, correction, flags);
        using Value = typename decltype(target.values)::non_const_value_type;
        if (flux.owner > Real{0} && !(static_cast<Value>(flux.owner) > Value{0})) {
            flags.set(scalar::detail::BadSystem); return;
        }
        const std::size_t i = static_cast<std::size_t>(c.owner);
        transport::detail::atomic_add_checked(target.values, target.entries.diagonal(i), flux.owner, flags);
        if constexpr (AddRhs)
            transport::detail::atomic_add_checked(target.rhs, i, -flux.constant, flags);
    }
};

} // namespace krona::transport::scalar::diffusion::detail
