#pragma once

#include "cli.hpp"

#include <krona/mpi/collectives.hpp>
#include <krona/solvers/incompressible/solver.hpp>
#include <krona/transport/balance/providers.hpp>

#include <Kokkos_Core.hpp>

#include <cstdio>

namespace krona::apps::incompressible_solver {

/// @brief Reduces absolute temperature extrema and maps nonfinite values to an invalid minimum.
struct TemperatureRange {
    using Reducer = Kokkos::MinMax<double>; ///< Combined minimum and maximum reduction.
    solvers::incompressible::ThermalCoupling<>::Field field; ///< Borrowed temperature field.

    /// @brief Accumulates a single owned cell into the local extrema.
    /// @param cell Owned cell index.
    /// @param range Partial reduction on the execution space.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell, Reducer::value_type& range) const {
        const double value = static_cast<double>(field.component(0)(cell));
        if (!Kokkos::isfinite(value)) range.min_val = 0;
        else {
            if (value < range.min_val) range.min_val = value;
            if (value > range.max_val) range.max_val = value;
        }
    }
};

/// @brief Solves one energy equation and checks the resulting absolute temperatures.
/// @tparam Boundary Physical boundary manager with thermal data.
/// @param energy Coupled scalar solver.
/// @param flow SIMPLE solver supplying the corrected face mass rates.
/// @param boundary Finalized manager shared with the flow solve.
/// @param thermal Material and heat source data.
/// @param field Temperature field updated by the energy solver.
/// @param time Physical time of the completed flow step.
/// @param verbosity Detail level shared by all ranks.
/// @param comm Solver communicator.
/// @param exec Execution instance shared with SIMPLE.
template<class Boundary>
void solve_temperature(solvers::incompressible::ThermalCoupling<>& energy,
                       const solvers::incompressible::SimpleSolver<>& flow, const Boundary& boundary,
                       const transport::incompressible::ThermalConfiguration& thermal,
                       solvers::incompressible::ThermalCoupling<>::Field field, ComputeReal time,
                       Verbosity verbosity, mpi::CommView comm, const execution::ExecutionSpace& exec) {
    const auto projected = transport::incompressible::temperature_boundary_view(boundary);
    const transport::UniformCoefficient<ComputeReal> conductivity{thermal.conductivity};
    const transport::balance::UniformSource<ComputeReal> source{thermal.source};
    const auto result = flow.options().time_scheme == transport::scalar::TimeScheme::Steady
        ? energy.solve_steady(flow, projected, conductivity, source)
        : energy.advance(flow, projected, conductivity, source);
    mpi::require(result.time == time, "Incompressible flow: temperature and velocity times differ");

    TemperatureRange::Reducer::value_type range;
    using Policy = Kokkos::RangePolicy<execution::ExecutionSpace, Kokkos::IndexType<std::size_t>>;
    Kokkos::parallel_reduce("incompressible/temperature_range", Policy(exec, 0, boundary.owned_cells()),
                            TemperatureRange{field}, TemperatureRange::Reducer{range});
    mpi::require(range.min_val > 0, "Incompressible flow: temperature must remain finite and positive");
    if (verbosity == Verbosity::quiet) return;
    const double minimum = mpi::allreduce<mpi::Reduction::min>(comm, range.min_val);
    const double maximum = mpi::allreduce<mpi::Reduction::max>(comm, range.max_val);
    if (comm.rank() != 0) return;
    std::fprintf(stderr, "KRONA %s: time=%.17g temperature=[%.9g, %.9g] K, updates=%zu\n",
                 program, static_cast<double>(time), minimum, maximum, result.linear_iterations.size());
    if (verbosity == Verbosity::detailed)
        for (std::size_t i = 0; i < result.linear_iterations.size(); ++i)
            std::fprintf(stderr, "KRONA %s: temperature update %zu, linear iterations=%d\n",
                         program, i + 1, result.linear_iterations[i]);
}

} // namespace krona::apps::incompressible_solver
