#pragma once

#include <krona/boundary/dispatch.hpp>
#include <krona/boundary/scalar/detail/kernels.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/numerics/gradient/validation.hpp>

namespace krona::boundary::scalar {

/// @brief Fills one extended component using a scalar manager or projected conditions.
/// @tparam Group Diagnostic group registered in the batch.
/// @tparam BadRelation Slot for invalid geometry, parameters or relations.
/// @tparam BadOutput Slot for invalid owner values or unrepresentable results.
/// @tparam Boundary Finalized source with scalar conditions and the boundary layout interface.
/// @tparam View Writable rank-one floating-point view, possibly strided.
/// @tparam Status Open diagnostic batch using the boundary execution instance.
/// @tparam Law Flux-to-gradient conversion for prescribed fluxes.
/// @tparam Correction Explicit tangential increment provider.
/// @param boundary Borrowed boundary traversal.
/// @param field Cells followed by one writable slot per local boundary face.
/// @param status Batch checked by the caller after submission.
/// @param law Conversion law, required for prescribed flux conditions.
/// @param correction Tangential increment provider using owned cells.
/// @param time Physical time supplied to the face context.
template<class Group = DiagnosticGroup, auto BadRelation = detail::BadRelation, auto BadOutput = detail::BadOutput,
         class Boundary, class View, class Status, class Law = NoFluxLaw,
         class Correction = numerics::gradient::NoCorrection>
void fill_component_async(const Boundary& boundary, View field, Status& status, Law law = {},
                          Correction correction = {}, typename Boundary::real_type time = 0) {
    using Real = typename Boundary::real_type;
    using Exec = typename Status::execution_space;
    static_assert(Kokkos::is_view<View>::value && View::rank == 1);
    static_assert(!std::is_const_v<typename View::value_type> && std::is_floating_point_v<typename View::value_type>);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename View::memory_space>::accessible);
    mpi::require(field.extent(0) >= boundary.required_field_size(), "Scalar boundary: field extent is too small");
    mpi::require(!field.extent(0) || (field.data() && field.stride(0)), "Scalar boundary: invalid View storage");
    if constexpr (!FluxLaw<Law, Real> && requires { boundary.needs_flux_law(); })
        mpi::require(!boundary.needs_flux_law(), "Scalar boundary: FIXED_FLUX requires a flux law with normal_gradient(context, flux)");
    const auto owned = boundary.owned_cells();
    numerics::gradient::validate_correction_data<Exec>(correction, owned);
    const auto flags = status.template device_flags<Group>(boundary.execution_space());
    using Fill = detail::FillBoundary<BadRelation, BadOutput, Real, View, Law, Correction, decltype(flags)>;
    boundary::for_each_face_async(boundary, Fill{field, law, correction, flags, owned}, time,
                                  "boundary/scalar/fill_component");
}

/// @brief Fills Cartesian face gradients and optionally scalar traces in a single traversal.
/// @tparam WriteValue Store the scalar trace as well as the gradient.
/// @tparam Boundary Scalar boundary manager or projected view.
/// @tparam View Rank-one scalar component, optionally read-only for gradient-only evaluation.
/// @tparam Gradient Writable field of Cartesian derivatives.
/// @tparam Status Open batch with scalar boundary diagnostics.
/// @tparam Law Conversion law for prescribed fluxes.
/// @param boundary Finalized scalar conditions.
/// @param field Scalar including ghost cells and a slot per boundary face.
/// @param gradient Current cell gradients with writable face slots.
/// @param status Diagnostics checked after submission.
/// @param law Conversion of flux to normal derivative.
/// @param time Physical time supplied to profiles.
template<bool WriteValue = true, class Boundary, class View, class Gradient, class Status, class Law>
void fill_gradient_async(const Boundary& boundary, View field, Gradient gradient, Status& status,
                         Law law, typename Boundary::real_type time) {
    using Real = typename Boundary::real_type;
    using Exec = typename Status::execution_space;
    static_assert(Gradient::components == 3 && View::rank == 1);
    static_assert(!WriteValue || !std::is_const_v<typename View::value_type>);
    static_assert(!std::is_const_v<typename Gradient::value_type>);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename View::memory_space>::accessible);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename Gradient::memory_space>::accessible);
    const auto size = boundary.required_field_size();
    mpi::require(field.extent(0) >= size && gradient.size() >= size, "Scalar boundary: missing face slots");
    if constexpr (!FluxLaw<Law, Real> && requires { boundary.needs_flux_law(); })
        mpi::require(!boundary.needs_flux_law(), "Scalar boundary: FIXED_FLUX requires a flux law");
    const auto flags = status.template device_flags<DiagnosticGroup>(boundary.execution_space());
    const detail::FillGradient<WriteValue, View, Gradient, decltype(flags)> sink{field, gradient, flags};
    const auto correction = numerics::gradient::GradientCorrection{numerics::gradient::cell_gradients(gradient)};
    using Kernel = detail::EvaluateBoundary<Real, decltype(sink), Law, decltype(correction), decltype(flags)>;
    boundary::for_each_face_async(boundary, Kernel{sink, law, correction, flags}, time, "boundary/scalar/fill_gradient");
}

} // namespace krona::boundary::scalar
