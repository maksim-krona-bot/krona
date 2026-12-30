#pragma once

#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/detail/views.hpp>
#include <krona/mesh/device/mesh_view.hpp>

namespace krona::transport {

/// @brief Interpolates cell data inside the mesh and uses the boundary slot at a boundary face.
/// @tparam Values Device reader indexed by an extended cell index.
/// @tparam Interpolation Rule for two cell values and the owner weight.
template<class Values, class Interpolation = ArithmeticCoefficient>
struct ExtendedCoefficient {
    Values values;               ///< Includes ghost cells and one entry per boundary face.
    LocalIndex cells;            ///< Number of owned and ghost cells.
    LocalIndex inner_faces;      ///< First boundary face.
    Interpolation interpolate{}; ///< Arithmetic interpolation also works when a contribution vanishes.

    /// @brief Checks that the boundary slots start at the expected offset.
    /// @tparam Exec Execution space reading the field.
    /// @tparam Space Memory space of the mesh.
    /// @param mesh Geometry used by the face operator.
    template<class Exec, class Space>
    void validate(const mesh::device::MeshView<Space>& mesh) const {
        mpi::require(mesh.sizes.n_cells == cells && mesh.sizes.n_inner_faces == inner_faces,
                     "Extended coefficient: inconsistent cell or face layout");
        const auto count = static_cast<std::size_t>(cells) + static_cast<std::size_t>(mesh.sizes.n_faces - inner_faces);
        detail::validate_provider<Exec>(values, count);
    }

    /// @brief Reads the same boundary slot for scalar and stress operators.
    /// @tparam Context Boundary or diffusion face context.
    /// @param c Face indices and interpolation weight.
    /// @return Coefficient at this face.
    template<class Context>
    KOKKOS_INLINE_FUNCTION auto operator()(const Context& c) const {
        using R = decltype(c.distance);
        if constexpr (requires { c.neighbour; c.owner_weight; }) {
            if (c.neighbour >= 0) {
                const R a = static_cast<R>(values(static_cast<std::size_t>(c.owner)));
                const R b = static_cast<R>(values(static_cast<std::size_t>(c.neighbour)));
                if (!Kokkos::isfinite(a) || a < R{0}) return a;
                if (!Kokkos::isfinite(b) || b < R{0}) return b;
                return interpolate(a, b, c.owner_weight);
            }
        }
        const auto i = static_cast<std::size_t>(cells) + static_cast<std::size_t>(c.face - inner_faces);
        return static_cast<R>(values(i));
    }
};

} // namespace krona::transport
