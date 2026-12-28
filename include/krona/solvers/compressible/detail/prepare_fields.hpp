#pragma once

#include <krona/solvers/compressible/detail/prepare_gradients.hpp>
#include <krona/solvers/compressible/detail/reconstruction.hpp>
#include <krona/solvers/compressible/detail/solver_declaration.hpp>
#include <krona/flow/detail/state_fields.hpp>

#include <type_traits>

namespace krona::solvers::compressible {

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::prepare_cell_fields(const Boundary& boundary, Real time) {
    mpi::require(boundary.execution_space() == exec_, "Flow: boundary uses another execution instance");
    field_halo_.exchange();
    detail::prepare_gradients(boundary, krona::flow::detail::primitive_views(field_), gradient_, field_,
                              gradients_, properties_, options_.viscous_enabled, status_, time);
    if (quadratic_) quadratic_->fit_async(exec_, field_);
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::finish_boundary(const Boundary& boundary, Real time) {
    const auto primitive = krona::flow::detail::primitive_views(field_);
    const auto corrections = detail::primitive_corrections(gradients_);
    status_.begin_async();
    if (options_.viscous_enabled)
        boundary.apply_async(primitive, status_, transport::viscous::WallHeatFlux{field_, properties_}, corrections, time);
    else
        boundary.apply_async(primitive, status_, boundary::scalar::NoFluxLaw{}, corrections, time);
    boundary.apply_gradient_async(field_, gradients_, status_);
    status_.check();
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_face_traces(const Visit& visit) const {
    if (!options_.reconstruction.reconstructs()) {
        const auto trace = rec::Trace{rec::CellSides{}, rec::FirstOrder{}};
        visit(trace, trace);
    } else if (quadratic_) {
        const auto trace = rec::Trace{rec::PointSides{}, quadratic_->formula()};
        visit(trace, trace);
    } else {
        const auto gradients = rec::gradient_pack(gradients_);
        detail::with_gradient_traces<Real>(options_.reconstruction, gradients, visit);
    }
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Rule, class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_face_reconstruction(const Rule& rule, const Visit& visit) {
    with_face_traces([&](const auto& inner, const auto& boundary) {
        const auto traces = rec::FaceTraces{inner, boundary, stencil_};
        const auto use_traces = [&](const auto& prepared) {
            derivative_halo_.exchange();
            visit(eu::Reconstruction{prepared, field_});
        };

        if (factors_) {
            const auto factors = fields::pack(factors_->view());
            if constexpr (std::is_same_v<Rule, eu::CentroidIntegration>)
                rec::compute_limiters_async<Real>(exec_, field_, cell_stencil_, rec::FaceChecks{traces}, factors);
            else
                rec::compute_limiters_async<Real>(exec_, field_, cell_stencil_,
                                                  rec::QuadratureFaceChecks{traces, rule}, factors);

            const auto limit = [&](const auto& trace) {
                if constexpr (std::is_same_v<decltype(trace.formula), rec::FirstOrder>)
                    return trace;
                else
                    return rec::Trace{trace.sides, rec::Limited{trace.formula, factors}};
            };
            use_traces(rec::FaceTraces{limit(inner), limit(boundary), stencil_});
        } else {
            use_traces(traces);
        }
    });
}

} // namespace krona::solvers::compressible
