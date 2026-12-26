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
    if (gradient_) {
        detail::prepare_gradients(boundary, krona::flow::detail::primitive_views(field_), *gradient_, field_,
                                  fields::pack(gradients_->view()), properties_, options_.viscous_enabled, status_, time);
    } else if (factors_) {
        // The limiter uses boundary samples even when the quadratic fit uses only cell values.
        status_.begin_async();
        boundary.apply_async(krona::flow::detail::primitive_views(field_), status_, boundary::scalar::NoFluxLaw{},
                             ph::Corrections<>{}, time);
        status_.check();
    }
    if (quadratic_) quadratic_->fit_async(exec_, field_);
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
        const auto gradients = rec::gradient_pack(fields::pack(gradients_->view()));
        detail::with_gradient_traces<Real>(options_.reconstruction, gradients, visit);
    }
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Rule, class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_face_reconstruction(const Rule& rule, const Visit& visit) {
    with_face_traces([&](const auto& inner, const auto& boundary) {
        const auto traces = rec::FaceTraces{inner, boundary, stencil_};
        const auto use_traces = [&](const auto& prepared) {
            if (derivative_halo_) derivative_halo_->exchange();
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
