#pragma once

#include <krona/transport/detail/checked_add.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/detail/face_mesh.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/scalar/detail/views.hpp>
#include <krona/transport/scalar/diffusion/detail/correction.hpp>
#include <krona/transport/scalar/diffusion/validate_coefficient.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>

namespace krona::transport::incompressible::detail {

/// @brief Extracts the scalar type configured on a scalar boundary manager or pressure projection view.
/// @tparam View `PressureProjectionView`, `boundary::scalar::Manager`, or compatible type.
template<class View>
struct ScalarBoundaryReal {
    static_assert(requires { typename View::real_type; } || requires { typename View::layout_type::real_type; },
                  "Incompressible transport: boundary view must expose real_type or layout_type::real_type");
};

/// @brief Specialization for views exposing `real_type` directly (such as `PressureProjectionView`).
/// @tparam View Boundary view exposing `real_type`.
template<class View> requires requires { typename View::real_type; }
struct ScalarBoundaryReal<View> {
    using type = typename View::real_type; ///< Scalar precision of the boundary conditions.
};

/// @brief Specialization for views exposing `layout_type::real_type` (such as `boundary::scalar::Manager`).
/// @tparam View Boundary manager exposing `layout_type::real_type`.
template<class View> requires (!requires { typename View::real_type; } &&
                               requires { typename View::layout_type::real_type; })
struct ScalarBoundaryReal<View> {
    using type = typename View::layout_type::real_type; ///< Scalar precision of the boundary conditions.
};

/// @brief Shorthand alias for the scalar precision carried by a scalar boundary view.
/// @tparam View `PressureProjectionView`, `boundary::scalar::Manager`, or compatible type.
template<class View>
using scalar_boundary_real_t = typename ScalarBoundaryReal<std::remove_cvref_t<View>>::type;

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
using scalar::diffusion::validate_face_coefficient;
using scalar::diffusion::detail::validate_gradients;
using scalar::diffusion::detail::validate_correction_data;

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
