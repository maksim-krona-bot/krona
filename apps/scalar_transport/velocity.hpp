#pragma once

#include <krona/boundary/patches.hpp>
#include <krona/math/vector3.hpp>
#include <krona/transport/scalar/config.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <limits>

namespace krona::apps::scalar_transport {

/// @brief Integrates the owner-outward mass flux of a prescribed uniform velocity.
/// @tparam Real Floating-point type used for convection.
/// @tparam Space Memory space of the boundary mask.
template<class Real, class Space>
struct MassFlux {
    math::Vector3<Real> velocity;                 ///< Uniform Cartesian velocity.
    Real density;                                 ///< Uniform mass density.
    Kokkos::View<const bool*, Space> impermeable; ///< Boundary slots with exactly zero mass flux.

    /// @brief Evaluates the flux for the supplied face or quadrature-point geometry.
    /// @tparam Context Geometry and indices for an interior or boundary face.
    /// @param c Evaluation context with area or quadrature weight and outward normal.
    /// @return Integrated owner-outward mass flux.
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const {
        if constexpr (requires { c.boundary_index; })
            if (impermeable.extent(0) != 0 && impermeable(c.boundary_index)) return Real{0};
        return density * c.area * (velocity.x*c.nx + velocity.y*c.ny + velocity.z*c.nz);
    }

    /// @brief Uses the same velocity and boundary mask at each quadrature point.
    /// @tparam Context Geometry and indices for an interior or boundary face.
    /// @param c Evaluation context carrying the point's area weight.
    /// @param point Index in the face rule, unused for uniform velocity.
    /// @return Integrated owner-outward mass flux for the point.
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real at_point(const Context& c, std::size_t /*point*/) const { return (*this)(c); }
};

/// @brief Binds the configured velocity and impermeable patch names on this rank.
/// @tparam Exec Execution space used to upload and read the mask.
/// @tparam Real Floating-point type used for convection.
/// @param exec Execution instance that uploads the mask.
/// @param options Uniform velocity and names of impermeable patches.
/// @param density Uniform mass density.
/// @param catalog Labelled boundary patches in the mesh.
/// @param first_boundary_face Local index of the first boundary face.
/// @param face_count Total local face count.
/// @return Device-callable mass flux provider.
template<class Exec, class Real>
[[nodiscard]] auto make_mass_flux(const Exec& exec, const transport::scalar::VelocityOptions& options,
                                  Real density, const boundary::PatchCatalog& catalog,
                                  LocalIndex first_boundary_face, LocalIndex face_count) {
    for (const auto component : options.value)
        mpi::require(std::abs(component) <= std::numeric_limits<Real>::max(),
                     "Scalar transport: velocity is unrepresentable");
    const math::Vector3<Real> velocity{static_cast<Real>(options.value[0]), static_cast<Real>(options.value[1]),
                                       static_cast<Real>(options.value[2])};

    using Space = typename Exec::memory_space;
    using Mask = Kokkos::View<bool*, Space>;
    Mask impermeable;
    if (!options.impermeable_patches.empty()) {
        impermeable = Mask(Kokkos::view_alloc(exec, "scalar_transport/impermeable"),
                           static_cast<std::size_t>(face_count - first_boundary_face));
        auto host = Kokkos::create_mirror_view(impermeable);
        Kokkos::deep_copy(host, false);
        for (const auto& name : options.impermeable_patches) {
            bool found = false;
            for (const auto& patch : catalog.patches()) {
                if (patch.name != name) continue;
                found = true;
                for (auto face = patch.range.begin; face < patch.range.end; ++face)
                    host(static_cast<std::size_t>(face - first_boundary_face)) = true;
            }
            mpi::require(found, "Scalar transport: unknown impermeable patch '" + name + "'");
        }
        Kokkos::deep_copy(exec, impermeable, host);
        exec.fence("scalar transport: impermeable patches ready");
    }
    return MassFlux<Real, Space>{velocity, density, impermeable};
}

} // namespace krona::apps::scalar_transport
