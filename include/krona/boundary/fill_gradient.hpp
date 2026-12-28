#pragma once

#include <krona/boundary/detail/fill_gradient.hpp>
#include <krona/fields/pack.hpp>

namespace krona::boundary {

/// @brief Extends gradients from current centroid samples without a second condition dispatch.
/// @details Resolve coupled vector conditions and tangential increments before calling this function.
/// @tparam Group Diagnostic group used by the calling operator.
/// @tparam Error Error slot for invalid face gradients.
/// @tparam Boundary Manager or projected view with grouped boundary geometry.
/// @tparam Values Extended field or component pack.
/// @tparam Gradients Extended writable field or pack with three derivatives per component.
/// @tparam Status Open diagnostic batch.
/// @param boundary Source of geometry, execution instance and local sizes.
/// @param values Current physical samples, in cell then boundary order.
/// @param gradients Cell gradients followed by one writable triple per component and face.
/// @param status Checked by the caller after submission.
template<class Group, auto Error, class Boundary, class Values, class Gradients, class Status>
void fill_gradients_async(const Boundary& boundary, const Values& values, const Gradients& gradients, Status& status) {
    using Exec = typename Status::execution_space;
    using Real = typename Boundary::real_type;
    const auto q = fields::pack(values);
    const auto g = fields::pack(gradients);
    static_assert(decltype(g)::writable);
    static_assert(decltype(g)::components == 3 * decltype(q)::components);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename decltype(q)::memory_space>::accessible);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename decltype(g)::memory_space>::accessible);
    const auto geometry = boundary.geometry_view();
    const auto size = boundary.required_field_size();
    mpi::require(q.size() >= size && g.size() >= size, "Boundary: missing extended gradient or field slots");
    const auto exec = boundary.execution_space();
    const auto flags = status.template device_flags<Group>(exec);
    const auto end = geometry.n_inner_faces +
                     static_cast<LocalIndex>(size - static_cast<std::size_t>(geometry.n_cells));
    using Kernel = detail::FillGradient<Real, Error, decltype(geometry), decltype(q), decltype(g), decltype(flags)>;
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    Kokkos::parallel_for("boundary/fill_gradients", Range(exec, geometry.n_inner_faces, end),
                         Kernel{geometry, q, g, flags, boundary.owned_cells()});
}

} // namespace krona::boundary
