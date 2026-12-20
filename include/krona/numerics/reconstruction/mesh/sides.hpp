#pragma once

#include <krona/numerics/reconstruction/mesh/stencil_data.hpp>

namespace krona::numerics::reconstruction {

/// @brief Supplies donor cell indices, with no geometry loads.
struct CellSides {
    /// @brief Returns the donor cell descriptor for one side of an inner face.
    /// @tparam Data Stencil context providing inner_face_count(), owner() and neighbour().
    /// @tparam Point Face-point descriptor exposing face.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the inner face.
    /// @param side Selects FaceSide::Owner or FaceSide::Neighbour.
    /// @return CellSide naming the donor cell.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION CellSide inner_side(const Data& data, const Point& point, FaceSide side) const {
        KOKKOS_ASSERT(point.face < data.inner_face_count());
        return CellSide{side == FaceSide::Owner
                        ? data.owner(point.face)
                        : data.neighbour(point.face)};
    }

    /// @brief Returns the adjacent owned cell descriptor for a physical boundary face.
    /// @tparam Data Stencil context providing boundary_cell().
    /// @tparam Point Face-point descriptor exposing face.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the boundary face.
    /// @return CellSide naming the adjacent owned cell.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION CellSide boundary_side(const Data& data, const Point& point) const {
        return CellSide{data.boundary_cell(point.face)};
    }

    /// @brief Reports the value and base-cell extents needed on inner faces.
    /// @tparam Data Stencil context providing inner_extents().
    /// @param data Shared mesh stencil context.
    /// @return Required StencilExtents for inner faces.
    template <class Data>
    StencilExtents inner_extents(const Data& data) const { return data.inner_extents(); }

    /// @brief Reports the value and base-cell extents needed on boundary faces.
    /// @tparam Data Stencil context providing boundary_extents().
    /// @param data Shared mesh stencil context.
    /// @return Required StencilExtents for boundary faces.
    template <class Data>
    StencilExtents boundary_extents(const Data& data) const { return data.boundary_extents(); }
};

/// @brief Supplies cell-relative point offsets for linear and quadratic Taylor schemes.
struct PointSides : CellSides {
    /// @brief Builds the cell-relative point descriptor for one side of an inner face.
    /// @tparam Data Stencil context providing face_centre() and cell_centre().
    /// @tparam Point Face-point descriptor exposing face and offset.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the inner face.
    /// @param side Selects FaceSide::Owner or FaceSide::Neighbour.
    /// @return PointSide containing the donor cell and offset from its centroid.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_side(const Data& data, const Point& point, FaceSide side) const {
        const auto base = CellSides::inner_side(data, point, side);
        return point_side(data, point, base.cell, data.face_centre(point.face));
    }

    /// @brief Builds owner and neighbour point descriptors sharing one face-centroid load.
    /// @tparam Data Stencil context providing face_centre() and cell_centre().
    /// @tparam Point Face-point descriptor exposing face and offset.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the inner face.
    /// @return SidePair holding the owner and neighbour PointSide descriptors.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_pair(const Data& data, const Point& point) const {
        const auto centre = data.face_centre(point.face);
        const auto left = CellSides::inner_side(data, point, FaceSide::Owner);
        const auto right = CellSides::inner_side(data, point, FaceSide::Neighbour);
        return SidePair{point_side(data, point, left.cell, centre), point_side(data, point, right.cell, centre)};
    }

    /// @brief Builds the cell-relative point descriptor for a physical boundary face.
    /// @tparam Data Stencil context providing face_centre() and cell_centre().
    /// @tparam Point Face-point descriptor exposing face and offset.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the boundary face.
    /// @return PointSide containing the owned boundary cell and offset from its centroid.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto boundary_side(const Data& data, const Point& point) const {
        const auto base = CellSides::boundary_side(data, point);
        return point_side(data, point, base.cell, data.face_centre(point.face));
    }

private:
    /// @brief Computes the displacement from cell's centroid to the requested face point.
    /// @tparam Data Stencil context providing cell_centre().
    /// @tparam Point Face-point descriptor exposing offset.
    /// @tparam Real Arithmetic type of face_centre.
    /// @param data Shared mesh stencil context.
    /// @param point Face-point offset relative to face_centre.
    /// @param cell Local base cell index.
    /// @param face_centre Face centroid coordinates.
    /// @return PointSide<Real> for cell.
    template <class Data, class Point, class Real>
    KOKKOS_INLINE_FUNCTION static auto point_side(const Data& data, const Point& point, std::size_t cell,
                                                  Vector<Real> face_centre) {
        return PointSide<Real>{cell, (face_centre - data.cell_centre(cell)) + math::cast<Real>(point.offset)};
    }
};

/// @brief Supplies oriented cell-to-cell and cell-to-boundary lines for MUSCL and TVD.
struct LineSides : CellSides {
    /// @brief Builds matching owner and neighbour line descriptors across an inner face.
    /// @tparam Data Stencil context providing centroids, normal and face-to-cell IDs.
    /// @tparam Point Face-point descriptor exposing face and offset.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the inner face.
    /// @return SidePair holding owner and neighbour LineSide descriptors with complementary fractions.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_pair(const Data& data, const Point& point) const {
        using Real = typename Data::real_type;
        const auto owner = data.owner(point.face);
        const auto neighbour = data.neighbour(point.face);
        const auto origin = data.cell_centre(owner);
        const auto span = data.cell_centre(neighbour) - origin;
        const auto offset = (data.face_centre(point.face) - origin) + math::cast<Real>(point.offset);

        // Intersect the centre-to-centre line with the plane through the evaluation point.
        // Both traces use the same fraction, even when evaluated in separate calls.
        const auto normal = data.face_normal(point.face);
        const Real denominator = math::dot(span, normal);
        KOKKOS_ASSERT(denominator != Real{0});
        const Real fraction = math::dot(offset, normal) / denominator;
        KOKKOS_ASSERT(fraction >= Real{0} && fraction <= Real{1});
        return SidePair{LineSide<Real>{owner, neighbour, offset, span, fraction},
                        LineSide<Real>{neighbour, owner, offset - span, -span, Real{1} - fraction}};
    }

    /// @brief Builds the line descriptor for one side of an inner face.
    /// @tparam Data Stencil context providing centroids, normal and face-to-cell IDs.
    /// @tparam Point Face-point descriptor exposing face and offset.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the inner face.
    /// @param side Selects FaceSide::Owner or FaceSide::Neighbour.
    /// @return LineSide for the requested side.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_side(const Data& data, const Point& point, FaceSide side) const {
        const auto pair = inner_pair(data, point);
        return side == FaceSide::Owner ? pair.left : pair.right;
    }

    /// @brief Builds the line descriptor connecting the boundary cell to the physical face sample.
    /// @tparam Data Stencil context providing centroids, boundary_cell() and boundary_sample().
    /// @tparam Point Face-point descriptor exposing face and offset.
    /// @param data Shared mesh stencil context.
    /// @param point Evaluation point on the boundary face.
    /// @return LineSide pointing from the owned cell centroid to the physical face centroid.
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto boundary_side(const Data& data, const Point& point) const {
        using Real = typename Data::real_type;
        const auto cell = data.boundary_cell(point.face);
        const auto span = data.face_centre(point.face) - data.cell_centre(cell);
        // The boundary value is sampled at the centroid. A skew correction moves it to the requested point.
        return LineSide<Real>{cell, data.boundary_sample(point.face), span + math::cast<Real>(point.offset),
                              span, Real{1}};
    }

    /// @brief Reports the extents needed on inner faces (including opposite ghost cells).
    /// @tparam Data Stencil context providing inner_extents().
    /// @param data Shared mesh stencil context.
    /// @return StencilExtents covering both base cells and opposite samples.
    template <class Data>
    StencilExtents inner_extents(const Data& data) const {
        const auto extent = data.inner_extents();
        return {extent.base_cells, extent.base_cells};  // The opposite cell can be a ghost.
    }

    /// @brief Reports the extents needed on boundary faces including appended boundary samples.
    /// @tparam Data Stencil context providing boundary_extents(bool).
    /// @param data Shared mesh stencil context.
    /// @return StencilExtents including physical-face sample entries.
    template <class Data>
    StencilExtents boundary_extents(const Data& data) const { return data.boundary_extents(true); }
};

} // namespace krona::numerics::reconstruction
