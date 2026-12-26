#pragma once

#include <krona/flow/primitive.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/numerics/riemann/types.hpp>
#include <krona/thermodynamics/state.hpp>

#include <type_traits>

namespace krona::solvers::compressible::detail {

namespace ri = numerics::riemann;

struct InviscidScale {
    template<class R>
    KOKKOS_INLINE_FUNCTION R operator()(krona::flow::Primitive<R, true>, const thermodynamics::AcousticState<R>&) const {
        return R{0};
    }
};

/// @brief Estimates the largest molecular diffusivity in the conservative equations.
template<class Properties, class Real>
struct DiffusiveScale {
    Properties properties;
    Real cv;
    Real bulk;

    KOKKOS_INLINE_FUNCTION Real operator()(krona::flow::Primitive<Real, true> state,
                                           const thermodynamics::AcousticState<Real>& thermo) const {
        const auto coefficients = properties.template evaluate<Real>(state);
        if (!coefficients.valid())
            return Kokkos::quiet_NaN_v<Real>;
        const Real momentum = (Real{4} / Real{3} * coefficients.dynamic_viscosity + bulk) / thermo.density;
        const Real thermal = coefficients.thermal_conductivity / (thermo.density * cv);
        return Kokkos::max(momentum, thermal);
    }
};

/// @brief Returns the positive projected distance to the opposite centre or the physical face.
template<class Real, class Mesh>
KOKKOS_INLINE_FUNCTION Real face_distance(Mesh mesh, std::size_t face, std::size_t cell) {
    const auto& g = mesh.geometry;
    const auto& c = mesh.connectivity;
    const auto owner = static_cast<std::size_t>(c.face_owner(face));
    const ri::Vector<GeometryReal> n{g.face_normal_x(face), g.face_normal_y(face), g.face_normal_z(face)};
    const ri::Vector<GeometryReal> xo{g.cell_centroid_x(cell), g.cell_centroid_y(cell), g.cell_centroid_z(cell)};
    if (face >= static_cast<std::size_t>(mesh.sizes.n_inner_faces)) {
        const ri::Vector<GeometryReal> xf{g.face_centroid_x(face), g.face_centroid_y(face), g.face_centroid_z(face)};
        return static_cast<Real>((xf - xo).dot(n));
    }
    const bool on_owner = cell == owner;
    const auto other = on_owner ? static_cast<std::size_t>(c.face_neigh(face)) : owner;
    const ri::Vector<GeometryReal> xn{g.cell_centroid_x(other), g.cell_centroid_y(other), g.cell_centroid_z(other)};
    return static_cast<Real>((xn - xo).dot(on_owner ? n : -n));
}

/// @brief Computes the diagonal coefficient for a local backward Euler pseudo-time update.
/// The face spectral sum gives V/dtau directly. A transient step also contributes w[0]*V.
/// @tparam Mesh Device mesh descriptor supplying face geometry and cell volumes.
/// @tparam Connectivity Device cell-to-face incidence descriptor.
/// @tparam Views Device descriptor supplying cell-centred primitives.
/// @tparam EOS Device-callable equation of state for the acoustic scale.
/// @tparam Real Arithmetic type of the spatial spectral sum.
/// @tparam Diffusion Policy supplying the molecular diffusivity scale.
template<class Mesh, class Connectivity, class Views, class EOS, class Real, class Diffusion>
struct PseudoTimeDiagonal {
    using Sum = std::common_type_t<Real, SolverReal>; ///< Precision used to combine diagonal contributions.
    Mesh mesh;                                        ///< Mesh geometry for the same local cell order as the matrix.
    Connectivity connectivity;                        ///< Incident faces for each owned cell.
    Views primitive;                                  ///< Current primitive values at cell centres.
    EOS eos;                                          ///< Equation of state used for the sound speed.
    Real cfl;                                         ///< Positive pseudo-time CFL.
    Sum physical_weight;                              ///< New-time derivative weight, zero for steady assembly.
    Diffusion diffusion;                              ///< Inviscid or molecular spectral scale.

    /// @brief Returns this owned cell's diagonal contribution or NaN for invalid inputs.
    /// @param cell Local index of the owned cell.
    KOKKOS_INLINE_FUNCTION Sum operator()(std::size_t cell) const {
        const auto& geometry = mesh.geometry;
        const auto state = primitive.template read<Real>(cell);
        thermodynamics::AcousticState<Real> thermo;
        if (!eos.try_acoustic_from_pT(state.pressure, state.temperature, thermo)) {
            return Kokkos::quiet_NaN_v<Sum>;
        }
        Real spectral_sum = 0;
        const Real diffusivity = diffusion(state, thermo);
        if (!Kokkos::isfinite(diffusivity) || diffusivity < Real{0}) {
            return Kokkos::quiet_NaN_v<Sum>;
        }
        for (auto k = connectivity.cell_faces_offsets(cell); k < connectivity.cell_faces_offsets(cell + 1); ++k) {
            const std::size_t face = static_cast<std::size_t>(connectivity.cell_faces(k));
            const ri::Vector<Real> normal{static_cast<Real>(geometry.face_normal_x(face)),
                                          static_cast<Real>(geometry.face_normal_y(face)),
                                          static_cast<Real>(geometry.face_normal_z(face))};
            Real speed = Kokkos::abs(state.velocity.dot(normal)) + thermo.sound_speed;
            if constexpr (!std::is_same_v<Diffusion, InviscidScale>) {
                const Real distance = face_distance<Real>(mesh, face, cell);
                if (!(distance > Real{0}) || !Kokkos::isfinite(distance)) {
                    return Kokkos::quiet_NaN_v<Sum>;
                }
                speed += Real{2} * diffusivity / distance;
            }
            spectral_sum += static_cast<Real>(geometry.face_area(face)) * speed;
        }

        const Sum pseudo = static_cast<Sum>(spectral_sum) / static_cast<Sum>(cfl);
        if (!Kokkos::isfinite(pseudo) || !(pseudo > Sum{0}))
            return Kokkos::quiet_NaN_v<Sum>;
        if (physical_weight == Sum{0}) return pseudo;
        return pseudo + physical_weight * static_cast<Sum>(mesh.geometry.cell_volume(cell));
    }
};

} // namespace krona::solvers::compressible::detail
