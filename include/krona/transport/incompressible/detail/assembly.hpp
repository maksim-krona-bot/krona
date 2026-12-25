#pragma once

#include <krona/mpi/error.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>
#include <krona/transport/scalar/detail/views.hpp>
#include <krona/transport/scalar/diffusion/face_flux.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::transport::incompressible::detail {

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

} // namespace krona::transport::incompressible::detail
