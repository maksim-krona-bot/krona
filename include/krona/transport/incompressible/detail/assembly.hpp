#pragma once

#include <krona/transport/detail/checked_add.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/detail/face_mesh.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/detail/views.hpp>
#include <krona/numerics/gradient/validation.hpp>
#include <krona/transport/diffusion/validate_coefficient.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>

namespace krona::transport::incompressible::detail {

/// @brief Scalar precision shared by patch managers and projected views.
/// @tparam View Boundary traversal supplying the pressure conditions.
template<class View>
using scalar_boundary_real_t = typename std::remove_cvref_t<View>::real_type;

/// @brief Writes a converted value to an entry owned by this thread and flags invalid conversions.
/// @tparam View Writable rank-one Kokkos view of floating-point entries.
/// @tparam Real Floating-point type of the computed value.
/// @tparam Flags Writable device flags containing the incompressible diagnostic group.
/// @param view Destination storage to update.
/// @param index Entry index in `view`.
/// @param value Computed value to convert and store.
/// @param flags Batch diagnostics flagged with `AssemblyFlag::BadSystem` on nonfinite input or overflow.
template<class View, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void store_checked(View view, std::size_t index, Real value, Flags flags) {
    using Value = typename View::non_const_value_type;
    const Value stored = static_cast<Value>(value);
    if (!Kokkos::isfinite(value) || !Kokkos::isfinite(stored)) {
        flags.set(AssemblyFlag::BadSystem);
        return;
    }
    view(index) = stored;
}

using transport::detail::add_checked;
using transport::detail::atomic_add_checked;
using transport::validate_face_coefficient;
using numerics::gradient::validate_gradients;
using numerics::gradient::validate_correction_data;

using transport::detail::validate_cell_faces;
using transport::detail::validate_face_mesh;

/// @brief Verifies that a boundary manager or projection view borrows the same compute mesh as `mesh`.
/// @tparam Space Kokkos memory space of the borrowed mesh view.
/// @tparam Boundary `boundary::physical::Manager`, `PressureProjectionView`, or `boundary::scalar::Manager`.
/// @param mesh Primary compute mesh passed to the incompressible operator.
/// @param boundary Boundary manager or projection view supplying boundary faces.
/// @param label Module prefix included in error messages.
template<class Space, class Boundary>
void validate_boundary_mesh(mesh::device::MeshView<Space> mesh, const Boundary& boundary,
                            std::string_view label) {
    transport::detail::validate_boundary_mesh(mesh, boundary,
        std::string(label) + ": boundary manager must use the same compute mesh");
}

} // namespace krona::transport::incompressible::detail
