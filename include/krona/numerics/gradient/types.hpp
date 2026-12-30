#pragma once

#include <krona/numerics/gradient/options.hpp>
#include <krona/mesh/aux_types.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>

namespace krona::numerics::gradient {

/// @brief Masks of the arrays that must be attached before constructing the operator.
struct Requirements {
    krona::mesh::device::MeshData mesh;      ///< Mandatory base mesh data groups.
    krona::mesh::AuxConnType connectivity;   ///< Mandatory auxiliary connectivity groups.
    krona::mesh::AuxGeomType geometry;       ///< Mandatory auxiliary geometry groups.
};

/// @brief Returns the mesh, connectivity and geometry groups needed to build the operator.
/// @param options Scheme and interpolation choice used to determine the groups.
/// @return Required mesh, auxiliary-connectivity and auxiliary-geometry masks.
/// @details The least-squares displacement cache is optional and can be attached separately.
[[nodiscard]] constexpr Requirements requirements(Options options = {}) noexcept {
    using MeshData = mesh::device::MeshData;
    using mesh::AuxConnType;
    using mesh::AuxGeomType;

    if (options.scheme != Scheme::GreenGaussCell &&
        options.scheme != Scheme::GreenGaussFace &&
        options.scheme != Scheme::LeastSquaresFace)
        mpi::fatal("Gradient: unknown scheme");

    if (options.interpolation != Interpolation::Arithmetic &&
        options.interpolation != Interpolation::AuxiliaryWeights)
        mpi::fatal("Gradient: unknown interpolation");

    // Current MeshData groups include the unused LS volumes, areas and normals.
    // Displacement vectors are an optional cache; centroids provide the fallback.
    return {MeshData::FaceCells | MeshData::Geometry,
            options.scheme == Scheme::GreenGaussFace ? AuxConnType::None : AuxConnType::CellFaces,
            options.scheme != Scheme::LeastSquaresFace &&
                    options.interpolation == Interpolation::AuxiliaryWeights ? AuxGeomType::FaceInterpolationWeights : AuxGeomType::None};
}

/// @brief Selects the owned cells whose gradients are written, from begin up to end.
/// @details With end == -1, selects all owned cells starting at begin.
struct CellRange {
    LocalIndex begin = 0, end = -1; ///< Half-open owned-cell interval [begin, end).
};

} // namespace krona::numerics::gradient
