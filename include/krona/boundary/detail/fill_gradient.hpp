#pragma once

#include <krona/boundary/gradient.hpp>
#include <krona/boundary/geometry_view.hpp>

namespace krona::boundary::detail {

/// @brief Extends component gradients using the physical face values already resolved by the BC.
/// @tparam Real Arithmetic type.
/// @tparam Error Diagnostic slot for invalid or unrepresentable output.
/// @tparam Geometry Mesh geometry for the boundary suffix.
/// @tparam Values Extended component pack.
/// @tparam Gradients Extended Cartesian triples, one per component.
/// @tparam Flags Diagnostic writer.
template<class Real, auto Error, class Geometry, class Values, class Gradients, class Flags>
struct FillGradient {
    Geometry geometry;   ///< Face geometry in local mesh order.
    Values values;       ///< Current owner and physical face samples.
    Gradients gradients; ///< Current owner and ghost gradients with writable boundary slots.
    Flags flags;         ///< Diagnostics for this batch.
    std::size_t owned;   ///< Number of valid owner indices.

    /// @brief Writes the Cartesian triples at one boundary face.
    /// @param face Local face index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        const auto owner = geometry.face_owner(static_cast<std::size_t>(face));
        if (owner < 0 || static_cast<std::size_t>(owner) >= owned) {
            flags.set(Error);
            return;
        }
        const auto c = geometry.template context<Real>(face);
        if (!(c.distance > Real{0}) || !Kokkos::isfinite(c.distance)) {
            flags.set(Error);
            return;
        }
        const auto o = static_cast<std::size_t>(c.owner);
        using Storage = typename Gradients::value_type;
        for (std::size_t k = 0; k < Values::components; ++k) {
            const std::size_t j = 3 * k;
            const math::Vector3<Real> g{static_cast<Real>(gradients(o, j)),
                                         static_cast<Real>(gradients(o, j + 1)),
                                         static_cast<Real>(gradients(o, j + 2))};
            const Real jump = static_cast<Real>(values(c.extended_index, k)) - static_cast<Real>(values(o, k));
            const auto result = math::cast<Storage>(trace_gradient(c, g, jump));
            if (!math::isfinite(result)) {
                flags.set(Error);
                return;
            }
            gradients(c.extended_index, j) = result.x;
            gradients(c.extended_index, j + 1) = result.y;
            gradients(c.extended_index, j + 2) = result.z;
        }
    }
};

} // namespace krona::boundary::detail
