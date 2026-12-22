#pragma once

#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>

namespace krona::test {

namespace reconstruction = numerics::reconstruction;

/// @brief Wraps a custom reconstruction formula with `PointSides`.
/// @tparam Formula Reconstruction formula functor compatible with `PointSides`.
/// @param formula Formula instance to bind.
/// @return `Trace` pairing `PointSides` with `formula`.
template<class Formula>
auto mesh_trace(Formula formula) {
    return reconstruction::Trace{reconstruction::PointSides{}, formula};
}

/// @brief Wraps a first-order reconstruction formula with `CellSides`.
/// @param formula First-order reconstruction formula.
/// @return `Trace` pairing `CellSides` with `formula`.
inline auto mesh_trace(reconstruction::FirstOrder formula) {
    return reconstruction::Trace{reconstruction::CellSides{}, formula};
}

/// @brief Wraps a MUSCL-kappa formula with `LineSides`.
/// @tparam Args Template arguments of `MusclKappa`.
/// @param formula MUSCL-kappa reconstruction formula.
/// @return `Trace` pairing `LineSides` with `formula`.
template<class... Args>
auto mesh_trace(reconstruction::MusclKappa<Args...> formula) {
    return reconstruction::Trace{reconstruction::LineSides{}, formula};
}

/// @brief Wraps a TVD formula with `LineSides`.
/// @tparam Args Template arguments of `Tvd`.
/// @param formula TVD reconstruction formula.
/// @return `Trace` pairing `LineSides` with `formula`.
template<class... Args>
auto mesh_trace(reconstruction::Tvd<Args...> formula) {
    return reconstruction::Trace{reconstruction::LineSides{}, formula};
}

/// @brief Builds `FaceTraces` using distinct formulas for interior and boundary faces.
/// @tparam Data Stencil data bundle consumed by `FaceTraces`.
/// @tparam Inner Reconstruction formula applied to interior faces.
/// @tparam Boundary Reconstruction formula applied to boundary faces.
/// @param data Borrowed mesh and geometry stencil views.
/// @param inner Interior reconstruction formula.
/// @param boundary Boundary reconstruction formula.
/// @return `FaceTraces` ready for transport operator fixtures.
template<class Data, class Inner, class Boundary>
auto mesh_traces(Data data, Inner inner, Boundary boundary) {
    return reconstruction::FaceTraces{mesh_trace(inner), mesh_trace(boundary), data};
}

/// @brief Builds `FaceTraces` using the same formula on both interior and boundary faces.
/// @tparam Data Stencil data bundle consumed by `FaceTraces`.
/// @tparam Formula Reconstruction formula applied to all faces.
/// @param data Borrowed mesh and geometry stencil views.
/// @param formula Reconstruction formula to bind on every face.
/// @return `FaceTraces` ready for transport operator fixtures.
template<class Data, class Formula>
auto mesh_traces(Data data, Formula formula) {
    return mesh_traces(data, formula, formula);
}

} // namespace krona::test
