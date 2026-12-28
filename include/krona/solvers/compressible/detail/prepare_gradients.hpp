#pragma once

#include <krona/boundary/physical/relations.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/transport/viscous/heat_flux.hpp>

#include <array>
#include <utility>

namespace krona::solvers::compressible::detail {

/// @brief Computes all owned primitive gradients in one stencil pass.
/// @tparam Gradient Cell gradient operator used for every component.
/// @tparam Primitives Primitive pack with ghosts and boundary samples ready.
/// @tparam Gradients Writable derivative pack in component and axis order.
/// @tparam C Primitive component indices.
/// @param gradient Applies the selected gradient formula.
/// @param q Supplies the scalar samples of each primitive component.
/// @param output Receives the x, y and z derivatives of each component.
template<class Gradient, class Primitives, class Gradients, std::size_t... C>
void apply_gradients(const Gradient& gradient, const Primitives& q, const Gradients& output,
                     std::index_sequence<C...>) {
    gradient.apply_set_async(std::array{q.template component<C>()...},
        std::array{output.template component<3 * C>()...},
        std::array{output.template component<3 * C + 1>()...},
        std::array{output.template component<3 * C + 2>()...});
}

/// @brief Binds the gradient used to correct one primitive at a boundary face.
/// @tparam C Index of the primitive component.
/// @tparam Gradients Pack with three derivative components per primitive.
/// @param output Supplies the most recently computed owned gradients.
/// @return Callable that projects the selected gradient onto the face offset.
template<std::size_t C, class Gradients>
auto boundary_correction(const Gradients& output) {
    namespace gr = numerics::gradient;
    return gr::GradientCorrection{gr::cell_gradients(output.template component<3 * C>(),
        output.template component<3 * C + 1>(), output.template component<3 * C + 2>())};
}

/// @brief Projects the primitive gradients onto the tangential offsets at boundary faces.
/// @tparam Gradients Pack containing the Cartesian derivatives.
/// @param output Current primitive gradients.
/// @return Corrections in pressure, velocity and temperature order.
template<class Gradients>
auto primitive_corrections(const Gradients& output) {
    namespace ph = boundary::physical;
    const ph::VectorCorrection velocity{boundary_correction<1>(output), boundary_correction<2>(output),
                                        boundary_correction<3>(output)};
    return ph::Corrections{boundary_correction<0>(output), velocity, boundary_correction<4>(output)};
}

/// @brief Fills physical boundary slots and computes gradients on owned cells.
/// Viscous runs update the boundary slots using the first gradient and recompute the gradient.
/// The caller exchanges gradient ghosts before assembling interface fluxes.
/// @tparam Boundary Finalized physical boundary manager.
/// @tparam Primitive Writable binding for primitive boundary slots.
/// @tparam Gradient Cell gradient operator for the selected stencil.
/// @tparam Q Pack supplying the primitive values.
/// @tparam G Writable pack of owned and ghost derivatives.
/// @tparam Properties Molecular transport law used to convert heat flux at the wall.
/// @tparam Status Diagnostic status including the physical boundary group.
/// @tparam Real Type of the boundary evaluation time.
/// @param boundary Evaluates the boundary conditions for the field.
/// @param primitive Reads owner values and receives boundary samples.
/// @param gradient Computes the derivatives from the samples.
/// @param q Primitive pack used by the gradient and wall heat-flux law.
/// @param output Receives the owned gradients.
/// @param properties Supplies the wall conductivity.
/// @param viscous Enables the second pass with corrected boundary samples.
/// @param status Checks boundary evaluation before each gradient pass.
/// @param time Physical time used for both passes.
template<class Boundary, class Primitive, class Gradient, class Q, class G, class Properties, class Status, class Real>
void prepare_gradients(const Boundary& boundary, Primitive primitive, const Gradient& gradient,
                       const Q& q, const G& output, const Properties& properties, bool viscous, Status& status, Real time) {
    namespace ph = boundary::physical;
    const auto evaluate = [&](const auto& law, const auto& corrections) {
        status.begin_async();
        boundary.apply_async(primitive, status, law, corrections, time);
        status.check();
        apply_gradients(gradient, q, output, std::make_index_sequence<Q::components>{});
    };

    if (!viscous) {
        evaluate(boundary::scalar::NoFluxLaw{}, ph::Corrections<>{});
        return;
    }

    const transport::viscous::WallHeatFlux heat{q, properties};
    evaluate(heat, ph::Corrections<>{});
    evaluate(heat, primitive_corrections(output));
}

} // namespace krona::solvers::compressible::detail
