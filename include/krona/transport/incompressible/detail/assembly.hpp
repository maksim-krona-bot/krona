#pragma once

#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/mpi/error.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/scalar/detail/views.hpp>
#include <krona/transport/scalar/diffusion/face_flux.hpp>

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

/// @brief Adds an increment to an entry owned by this thread and flags invalid conversions or sums.
/// @tparam View Writable rank-one Kokkos view of floating-point entries.
/// @tparam Real Floating-point type of the incoming increment.
/// @tparam Flags Writable device flags containing the incompressible diagnostic group.
/// @param view Destination storage to update.
/// @param index Entry index in `view`.
/// @param increment Contribution to add.
/// @param flags Batch diagnostics flagged with `AssemblyFlag::BadSystem` on invalid conversion or sum.
template<class View, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void add_checked(View view, std::size_t index, Real increment, Flags flags) {
    using Value = typename View::non_const_value_type;
    const Value value = static_cast<Value>(increment);
    const Value result = view(index) + value;
    if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(value) || !Kokkos::isfinite(result)) {
        flags.set(AssemblyFlag::BadSystem);
        return;
    }
    view(index) = result;
}

/// @brief Atomically adds an increment to a view entry and flags invalid conversions or sums.
/// @tparam View Writable rank-one Kokkos view of floating-point entries.
/// @tparam Real Floating-point type of the incoming increment.
/// @tparam Flags Writable device flags containing the incompressible diagnostic group.
/// @param view Destination storage to increment.
/// @param index Entry index in `view`.
/// @param increment Contribution to add.
/// @param flags Batch diagnostics flagged with `AssemblyFlag::BadSystem` on invalid conversion or sum.
template<class View, class Real, class Flags>
KOKKOS_INLINE_FUNCTION void atomic_add_checked(View view, std::size_t index, Real increment, Flags flags) {
    using Value = typename View::non_const_value_type;
    const Value value = static_cast<Value>(increment);
    if (!Kokkos::isfinite(increment) || !Kokkos::isfinite(value)) {
        flags.set(AssemblyFlag::BadSystem);
        return;
    }
    const Value previous = Kokkos::atomic_fetch_add(&view(index), value);
    if (!Kokkos::isfinite(previous + value)) flags.set(AssemblyFlag::BadSystem);
}

/// @brief Validates a gradient reader against the required cell count and execution space.
/// @tparam Exec Kokkos execution space that will read the gradients.
/// @tparam Gradients Gradient reader type (for example `numerics::gradient::CellGradients`).
/// @param gradients Gradient reader instance to validate.
/// @param count Minimum number of cells that must be readable.
template<class Exec, class Gradients>
void validate_gradients(const Gradients& gradients, std::size_t count) {
    if constexpr (requires { gradients.template validate<Exec>(count); }) {
        mpi::guarded([&] { gradients.template validate<Exec>(count); });
    } else {
        if constexpr (requires { typename Gradients::memory_space; })
            static_assert(Kokkos::SpaceAccessibility<Exec, typename Gradients::memory_space>::accessible);
        if constexpr (requires { gradients.size(); })
            mpi::require(gradients.size() >= count, "Incompressible transport: gradient extent is too short");
    }
}

/// @brief Validates storage for built-in face coefficient providers used on mesh faces.
/// @tparam Exec Kokkos execution space that will read the coefficient view.
/// @tparam Space Memory space of the borrowed mesh view.
/// @tparam Coefficient Coefficient provider type (built-in or custom callable).
/// @param mesh Borrowed mesh defining `n_own`, `n_cells`, `n_inner_faces`, and `n_faces`.
/// @param coefficient Coefficient provider instance to validate.
template<class Exec, class Space, class Coefficient>
void validate_face_coefficient(mesh::device::MeshView<Space> mesh, const Coefficient& coefficient) {
    if constexpr (requires { coefficient.values; }) {
        using C = std::remove_cvref_t<Coefficient>;
        if constexpr (std::is_same_v<C, transport::FaceCoefficient<decltype(coefficient.values)>>) {
            scalar::detail::validate_view<Exec>(coefficient.values, static_cast<std::size_t>(mesh.sizes.n_faces));
        } else if constexpr (std::is_same_v<C, transport::OwnerCellCoefficient<decltype(coefficient.values)>>) {
            mpi::require(mesh.sizes.n_inner_faces == 0,
                         "Incompressible transport: OwnerCellCoefficient is exterior-only; use InterpolatedCellCoefficient for interior faces");
            scalar::detail::validate_view<Exec>(coefficient.values, static_cast<std::size_t>(mesh.sizes.n_own));
        } else if constexpr (scalar::diffusion::needs_geometric_weight<C>) {
            scalar::detail::validate_view<Exec>(coefficient.values, static_cast<std::size_t>(mesh.sizes.n_cells));
        }
    }
}

/// @brief Validates primary mesh sizes and attached face/cell arrays required by face-based kernels.
/// @tparam Space Kokkos memory space of the borrowed mesh view.
/// @param mesh Borrowed device mesh view to validate.
/// @param label Module prefix included in error messages.
template<class Space>
void validate_face_mesh(mesh::device::MeshView<Space> mesh, std::string_view label) {
    mpi::require(mesh.sizes.faces_grouped, std::string(label) + ": faces must be grouped");
    mpi::require(mesh.sizes.n_own >= 0 && mesh.sizes.n_cells >= mesh.sizes.n_own &&
                     mesh.sizes.n_internal_faces >= 0 &&
                     mesh.sizes.n_internal_faces <= mesh.sizes.n_inner_faces &&
                     mesh.sizes.n_faces >= mesh.sizes.n_inner_faces &&
                     mesh.has(mesh::device::MeshData::FaceCells |
                              mesh::device::MeshData::CellGeometry |
                              mesh::device::MeshData::FaceGeometry),
                 std::string(label) + ": attach face connectivity, cell geometry, and face geometry");
}

/// @brief Validates that `CellFaces` adjacency matches `mesh` whenever the caller requires it.
/// @tparam Space Kokkos memory space of the borrowed mesh and connectivity views.
/// @param mesh Primary compute mesh view.
/// @param connectivity Auxiliary cell-to-face connectivity view.
/// @param required True when `CellFaces` must be present on this rank.
/// @param label Module prefix included in error messages.
template<class Space>
void validate_cell_faces(mesh::device::MeshView<Space> mesh,
                         mesh::device::AuxConnectivityView<Space> connectivity,
                         bool required, std::string_view label) {
    if (!required) return;
    const auto owned = static_cast<std::size_t>(mesh.sizes.n_own);
    mpi::require(connectivity.has_cell_faces() && connectivity.n_faces == mesh.sizes.n_faces &&
                     connectivity.n_cells_own == mesh.sizes.n_own &&
                     connectivity.cell_faces_offsets.extent(0) == owned + 1,
                 std::string(label) + ": attach CellFaces adjacency for the compute mesh");
}

/// @brief Verifies that a boundary manager or projection view borrows the same compute mesh as `mesh`.
/// @tparam Space Kokkos memory space of the borrowed mesh view.
/// @tparam Boundary `boundary::physical::Manager`, `PressureProjectionView`, or `boundary::scalar::Manager`.
/// @param mesh Primary compute mesh passed to the incompressible operator.
/// @param boundary Boundary manager or projection view supplying boundary faces.
/// @param label Module prefix included in error messages.
template<class Space, class Boundary>
void validate_boundary_mesh(mesh::device::MeshView<Space> mesh, const Boundary& boundary,
                            std::string_view label) {
    const auto b = boundary.geometry_view();
    const auto& g = mesh.geometry;
    mpi::require(b.n_cells == mesh.sizes.n_cells && b.n_inner_faces == mesh.sizes.n_inner_faces &&
                     b.face_owner.data() == mesh.connectivity.face_owner.data() &&
                     b.cell_x.data() == g.cell_centroid_x.data() &&
                     b.cell_y.data() == g.cell_centroid_y.data() &&
                     b.cell_z.data() == g.cell_centroid_z.data() &&
                     b.face_x.data() == g.face_centroid_x.data() &&
                     b.face_y.data() == g.face_centroid_y.data() &&
                     b.face_z.data() == g.face_centroid_z.data() &&
                     b.normal_x.data() == g.face_normal_x.data() &&
                     b.normal_y.data() == g.face_normal_y.data() &&
                     b.normal_z.data() == g.face_normal_z.data() &&
                     b.face_area.data() == g.face_area.data(),
                 std::string(label) + ": boundary manager must use the same compute mesh");
}

/// @brief Validates a gradient correction policy (or skips `NoCorrection`).
/// @tparam Exec Kokkos execution space that will evaluate the correction.
/// @tparam Correction `numerics::gradient::NoCorrection`, `GradientCorrection`, or custom policy.
/// @param correction Correction instance to validate.
/// @param count Minimum number of cells the correction must cover.
template<class Exec, class Correction>
void validate_correction(const Correction& correction, std::size_t count) {
    if constexpr (!std::is_same_v<std::remove_cvref_t<Correction>, numerics::gradient::NoCorrection>) {
        if constexpr (requires { correction.gradients; })
            validate_gradients<Exec>(correction.gradients, count);
        else if constexpr (requires { correction.template validate<Exec>(count); })
            mpi::guarded([&] { correction.template validate<Exec>(count); });
    }
}

} // namespace krona::transport::incompressible::detail
