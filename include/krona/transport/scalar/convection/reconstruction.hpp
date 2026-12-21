#pragma once

#include <krona/numerics/reconstruction/face_traces.hpp>
#include <krona/transport/scalar/convection/types.hpp>

#include <type_traits>

namespace krona::transport::scalar::convection {

/// @brief Adapts a component of the reconstructed traces to scalar upwind corrections.
/// @tparam Traces Bound side providers and formulas for inner and boundary faces.
/// @tparam Values Samples read by the trace formulas.
template <class Traces, class Values>
struct Reconstruction {
    Traces traces;             ///< Bound reconstruction formulas for inner and boundary faces.
    Values values;             ///< Value pack read by the trace formulas (local cell order plus needed boundary slots).
    std::size_t component = 0; ///< Index of the scalar being transported in the value pack.

    /// @brief Returns the increment on the upwind side chosen by the mass flux at a face centroid.
    /// @tparam Real Arithmetic type used by the transport kernel.
    /// @param context Inner-face index and geometry.
    /// @param from_owner True when the donor is the owner of the face.
    /// @return Reconstructed increment relative to the donor cell value.
    template <class Real>
    KOKKOS_INLINE_FUNCTION Real interior(const InteriorFaceContext<Real>& context, bool from_owner) const {
        return interior<Real>(numerics::reconstruction::FacePoint<>{static_cast<std::size_t>(context.face)},
                              from_owner);
    }

    /// @brief Returns the increment on the upwind side chosen by the mass flux at a face point.
    /// @tparam Real Arithmetic type used by the transport kernel.
    /// @param point Face index and quadrature-point slot.
    /// @param from_owner True when the donor is the owner of the face.
    /// @return Reconstructed increment relative to the donor cell value.
    template <class Real>
    KOKKOS_INLINE_FUNCTION Real interior(numerics::reconstruction::FacePoint<> point, bool from_owner) const {
        namespace rec = numerics::reconstruction;
        const auto side = from_owner ? rec::FaceSide::Owner : rec::FaceSide::Neighbour;
        return traces.template inner_increment<Real>(values, point, side, component);
    }

    /// @brief Returns the increment from the adjacent cell centre to an outflow face centroid.
    /// @tparam Real Arithmetic type used by the transport kernel.
    /// @param context Boundary face for which to evaluate the increment.
    /// @return Reconstructed increment relative to the owner cell value.
    template <class Real>
    KOKKOS_INLINE_FUNCTION Real boundary(const boundary::FaceContext<Real>& context) const {
        return boundary<Real>(numerics::reconstruction::FacePoint<>{static_cast<std::size_t>(context.face)});
    }

    /// @brief Returns the increment from the adjacent cell centre to an outflow face point.
    /// @tparam Real Arithmetic type used by the transport kernel.
    /// @param point Boundary face index and quadrature-point slot.
    /// @return Reconstructed increment relative to the owner cell value.
    template <class Real>
    KOKKOS_INLINE_FUNCTION Real boundary(numerics::reconstruction::FacePoint<> point) const {
        return traces.template boundary_increment<Real>(values, point, component);
    }
};

/// @brief Selects the scalar component used by this transport operator.
/// @tparam Traces Bound formulas and side providers.
/// @tparam Values Sampled field type.
/// @param traces Traces to evaluate. Their arrays must stay alive through the kernel.
/// @param values Samples in local cell order with any boundary entries required by the traces.
/// @param component Index of this scalar in the value pack.
/// @return `Reconstruction` adapter bound to `traces`, `values`, and `component`.
template <class Traces, class Values>
auto make_reconstruction(Traces traces, Values values, std::size_t component = 0) {
    return Reconstruction<Traces, Values>{traces, values, component};
}

namespace detail {
/// @brief Selects kernels that evaluate a high-order increment.
/// @tparam R Reconstruction policy passed to convection.
template <class R>
inline constexpr bool reconstructed = !std::is_same_v<R, NoReconstruction>;

/// @brief Custom reconstruction policies manage their own input checks.
/// @tparam Exec Execution space used by the operator.
/// @tparam R Reconstruction policy with no built-in field checks.
template <class Exec, class R>
void validate_reconstruction(const R&, std::size_t, bool) {}

/// @brief Checks the component and the views needed by the face formulas before launch.
/// @tparam Exec Execution space that will read the reconstruction inputs.
/// @tparam Traces Bound formulas and side providers.
/// @tparam Values Sampled field type.
/// @param reconstruction Adapter supplying the scalar's face increments.
/// @param cells Number of owned and ghost cells expected by convection.
/// @param with_boundary Whether to also check the boundary formula's inputs.
template <class Exec, class Traces, class Values>
void validate_reconstruction(const Reconstruction<Traces, Values>& reconstruction, std::size_t cells,
                             bool with_boundary) {
    mpi::require(reconstruction.component < Values::components,
                 "Scalar convection: invalid reconstruction component");
    mpi::require(reconstruction.values.size() >= cells, "Scalar convection: reconstruction input extent is too short");
    reconstruction.traces.template validate_inner<Exec>(reconstruction.values);
    if (with_boundary)
        reconstruction.traces.template validate_boundary<Exec>(reconstruction.values);
}

} // namespace detail
} // namespace krona::transport::scalar::convection