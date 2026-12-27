#pragma once

#include <krona/solvers/compressible/detail/pseudo_time.hpp>
#include <krona/solvers/compressible/detail/residual_norms.hpp>
#include <krona/solvers/compressible/detail/solver_declaration.hpp>
#include <krona/solvers/compressible/detail/state.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/euler/wall_jacobian.hpp>

#include <cmath>
#include <type_traits>

namespace krona::solvers::compressible {

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class Reconstruction, class Rule>
void Solver<Exec, Real, Properties, EOS, Storage>::assemble_residual(const Boundary& boundary, 
                                                                     const Reconstruction& reconstruction, const Rule& rule,
                                                                     const StepContext& step, IterationResult& result) {
    residual_.fill_async(exec_, AccumulationReal{0});
    const auto output = fields::pack(residual_.view());
    status_.begin_async();
    euler_.add_inner_residual_async(reconstruction, output, status_, {}, {}, rule);
    euler_.add_boundary_residual_async(reconstruction, output, boundary, status_,
                                       eu::EvaluatedExterior<>{}, step.time, {}, rule);

    if (viscous_)
        viscous_->add_residual_async(field_, fields::pack(gradients_->view()), output, boundary, status_, step.time);
    std::visit([&](const auto& derivative) {
        using Derivative = std::remove_cvref_t<decltype(derivative)>;
        if constexpr (!std::is_same_v<Derivative, std::monostate>) {
            const auto mass = tt::CellMass{mesh_.geometry.cell_volume};
            temporal_.add_residual_async(conserved_, output, status_, derivative, mass,
                history_->template history<Derivative::history_size>(mass));
        }
    }, step.derivative);
    const auto squares = detail::pack_residual(exec_, euler_.plan().communicator(), output, rhs_);
    double total_square = 0;
    for (std::size_t c = 0; c < squares.size(); ++c) {
        result.equation_residual_norms[c] = std::sqrt(squares[c]);
        total_square += squares[c];
    }
    result.residual_norm = std::sqrt(total_square);
    mpi::require(std::isfinite(result.residual_norm), "Flow: nonfinite residual norm");
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary, class BoundaryReconstruction>
void Solver<Exec, Real, Properties, EOS, Storage>::assemble_jacobian(const Boundary& boundary,
                                                                     const BoundaryReconstruction& reconstruction,
                                                                     const StepContext& step) {
    const auto target = transport::assembly::make_block_view(matrix_, assembly_, exec_);
    Kokkos::deep_copy(exec_, target.blocks, SolverReal{0});

    // The compact implicit stencil uses cell-centred values on inner faces.
    const auto& values = field_;
    euler_.add_inner_jacobian_async(target, values, status_, eu::FrozenRusanov{eos_});
    euler_.add_boundary_jacobian_async(target, reconstruction, boundary, status_, eu::EvaluatedExterior<>{},
                                       step.time, {}, eu::WallLinearization{eu::RusanovWallPressure{}});

    const auto primitive = krona::flow::detail::primitive_views(field_);
    const auto cfl = static_cast<Real>(options_.pseudo_time.cfl);
    const auto weight = std::visit([](const auto& derivative) -> TemporalReal {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(derivative)>, std::monostate>)
            return TemporalReal{0};
        else return derivative.weights[0];
    }, step.derivative);
    if (viscous_) {
        viscous_->add_jacobian_async(values, fields::pack(gradients_->view()), target, boundary, status_, step.time);
        const detail::DiffusiveScale scale{properties_, static_cast<Real>(eos_.cv()),
                                           static_cast<Real>(options_.bulk_viscosity)};
        temporal_.add_jacobian_async(target, status_,
            detail::PseudoTimeDiagonal{mesh_, connectivity_, primitive, eos_, cfl, weight, scale});
    } else {
        temporal_.add_jacobian_async(target, status_,
            detail::PseudoTimeDiagonal{mesh_, connectivity_, primitive, eos_, cfl, weight, detail::InviscidScale{}});
    }
}

} // namespace krona::solvers::compressible
