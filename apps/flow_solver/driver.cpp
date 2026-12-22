#include "driver.hpp"
#include "cli.hpp"
#include "initial_field.hpp"
#include "molecular_properties.hpp"
#include "output.hpp"

#include <krona/boundary/physical/tabulated_config.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/solvers/flow/solver.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/transport/compressible/config.hpp>

#include "../field_snapshot.hpp"
#include "../krona.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>

namespace krona::apps::flow_solver {
namespace {

namespace ct = transport::compressible;
namespace fs = solvers::flow;
namespace ph = boundary::physical;
namespace gr = numerics::gradient;

using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Gas = thermodynamics::IdealGas<Real>;

void broadcast_options(Options& options, mpi::CommView comm) {
    std::array settings{static_cast<int>(options.problem), static_cast<int>(options.verbosity)};
    mpi::broadcast(comm, std::span{settings});
    toml_config::broadcast(options.mesh, comm);
    toml_config::broadcast(options.config, comm);
    toml_config::broadcast(options.boundary, comm);
    toml_config::broadcast(options.output_directory, comm);
    options.problem = static_cast<Case>(settings[0]);
    options.verbosity = static_cast<Verbosity>(settings[1]);
}

linalg::SolverOptions linear_options(const ct::LinearOptions& input) {
    linalg::SolverOptions options;
    options.method = input.method;
    options.preconditioner = input.preconditioner;
    options.relative_tolerance = input.relative_tolerance;
    options.absolute_tolerance = input.absolute_tolerance;
    options.maximum_iterations = input.maximum_iterations;
    options.restart_length = input.restart_length;
    options.verify_residual = input.verify_residual;
    options.trilinos.orthogonalization = input.trilinos.orthogonalization;
    options.trilinos.relaxation_type = input.trilinos.relaxation_type;
    options.trilinos.relaxation_sweeps = input.trilinos.relaxation_sweeps;
    options.trilinos.relaxation_damping = input.trilinos.relaxation_damping;
    options.trilinos.rbiluk_level_of_fill = input.trilinos.rbiluk_level_of_fill;
    options.trilinos.preconditioner_update_every = input.trilinos.preconditioner_update_every;
    return options;
}

Real compute_value(double value, const char* message) {
    mpi::require(std::abs(value) <= static_cast<double>(Kokkos::finite_max_v<Real>), message);
    return static_cast<Real>(value);
}

void report_iteration(int index, const fs::IterationResult& iteration, mpi::CommView comm) {
    const auto& timing = iteration.timings;
    const std::array local{timing.total, timing.prepare_fields, timing.residual, timing.jacobian,
                           timing.linear_solve, timing.update_state};
    std::array<double, local.size()> maximum{};
    mpi::reduce<mpi::Reduction::max>(comm, std::span{local}, std::span{maximum});
    if (comm.rank() != 0) return;

    std::fprintf(stderr, "KRONA %s: iteration %d, residual %.9e\n",
                 program, index, iteration.residual_norm);
    const auto& norms = iteration.equation_residual_norms;
    std::fprintf(stderr, "KRONA %s: residual L2 mass=%.9e mom_x=%.9e mom_y=%.9e mom_z=%.9e energy=%.9e\n",
                 program, norms[0], norms[1], norms[2], norms[3], norms[4]);
    if (iteration.linear_iterations) {
        std::fprintf(stderr, "KRONA %s: linear iterations %d\n", program, *iteration.linear_iterations);
        if (iteration.linear_residual_norm)
            std::fprintf(stderr, "KRONA %s: linear true residual L2 %.9e\n", program, *iteration.linear_residual_norm);
        std::fprintf(stderr,
            "KRONA %s: wall ms (rank max) total=%.3f fields=%.3f residual=%.3f jacobian=%.3f linear=%.3f update=%.3f\n\n",
            program, 1000 * maximum[0], 1000 * maximum[1], 1000 * maximum[2], 1000 * maximum[3],
            1000 * maximum[4], 1000 * maximum[5]);
    } else {
        std::fprintf(stderr, "KRONA %s: wall ms (rank max) total=%.3f fields=%.3f residual=%.3f\n\n",
                     program, 1000 * maximum[0], 1000 * maximum[1], 1000 * maximum[2]);
    }
}

int solve(const Options& options, mpi::CommView comm) {
    // parse solver and boundary config
    const auto config = ct::read_config(options.config, comm);
    const auto bc_config = ph::read_config(options.boundary, comm);
    const auto output_directory = options.output_directory.empty() ? config.output_directory
                                                                                                : std::filesystem::path{options.output_directory};
    const bool write_output = !output_directory.empty();

    // initialize perfect gas and molecular properties policies
    const Gas gas{compute_value(config.gamma, "Flow: gamma is unrepresentable"),
                  compute_value(config.gas_constant, "Flow: gas_constant is unrepresentable")};
    gas.validate();
    auto properties = molecular_properties(config.molecular, gas);

    // Configure the shared steady/transient solver.
    fs::Options settings;
    settings.viscous_enabled = config.viscous_enabled;
    settings.bulk_viscosity = config.molecular.bulk_viscosity;
    settings.flux = config.flux;
    settings.quadrature = config.quadrature;
    settings.reconstruction = config.reconstruction;
    settings.gradient = config.gradient;
    settings.pseudo_time = config.pseudo_time;
    settings.linear = linear_options(config.linear);
    if (config.time_scheme != ct::TimeScheme::Steady)
        settings.time = fs::TimeOptions{config.time_scheme, config.time_step};
    settings.measure_iteration_time = options.verbosity == Verbosity::detailed;

    // read decomposed mesh in krona h5 format
    const Exec exec;
    io::solver_mesh::BlockLayout block;
    const auto host = io::solver_mesh::import_mesh_hdf5(options.mesh, comm, block);
    mpi::require(host.n_cells_g > 0, "Flow: solver mesh must contain cells");
    if (write_output) create_snapshot_directory(output_directory, comm);

    // build host auxiliary geometry and connectivity
    const bool extended = settings.needs_boundary_samples();
    const bool needs_gradients = settings.needs_gradients();
    const auto geometry_mask = needs_gradients ? gr::requirements(settings.gradient).geometry : mesh::AuxGeomType::None;
    const auto host_geometry = mesh::host::build_aux_geometry(host, geometry_mask);
    const auto host_connectivity = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellFaces);

    // upload mesh, aux geometry and connectivity to device
    const mesh::device::MeshStorage device(host, {}, exec);
    const mesh::device::AuxConnectivityStorage connectivity(host_connectivity, exec);
    const mesh::device::AuxGeometryStorage geometry(host_geometry, exec);
    const auto mesh_view = device.view();
    const auto owned = static_cast<std::size_t>(mesh_view.sizes.n_own);

    // initialize boundary manager
    const boundary::BoundaryLayout<Exec, Real> layout(host, mesh_view, exec);
    using Model = ph::Compressible<Gas, ph::PerfectGasCharacteristics>;
    ph::TabulatedManager<Model, Exec, Real> boundary(layout, Model{gas, {}});
    ph::configure_tabulated(boundary, bc_config, host, comm);
    boundary.finalize();

    const std::size_t cells = static_cast<std::size_t>(mesh_view.sizes.n_cells);
    const std::size_t field_size = extended ? boundary.required_field_size() : cells;
    const auto location = extended ? fields::FieldLocation::CellExtnd : fields::FieldLocation::Cell;

    // allocate primitive values (on devece)
    fields::FieldStorage<StorageReal, 1, Exec> pressure("pressure", field_size, location, exec);
    fields::FieldStorage<StorageReal, 3, Exec> velocity("velocity", field_size, location, exec);
    fields::FieldStorage<StorageReal, 1, Exec> temperature("temperature", field_size, location, exec);
    const auto primitives = fields::pack(pressure.view(), velocity.view(), temperature.view());

    // allocate conservative values (on devece)
    constexpr auto own = fields::FieldLocation::OwnCell;
    fields::FieldStorage<Real, 1, Exec> density("density", owned, own, exec);
    fields::FieldStorage<Real, 3, Exec> momentum("momentum", owned, own, exec);
    fields::FieldStorage<Real, 1, Exec> energy("total_energy_density", owned, own, exec);
    const auto conserved = fields::pack(density.view(), momentum.view(), energy.view());

    using Solver = fs::Solver<Exec, Real, decltype(properties)>;

    // allocate gradients if needed
    const auto gradient_size = needs_gradients ? cells : 0;
    constexpr auto cell = fields::FieldLocation::Cell;
    fields::FieldStorage<StorageReal, 3, Exec> grad_pressure("grad_pressure", gradient_size, cell, exec);
    fields::FieldStorage<StorageReal, 9, Exec> grad_velocity("grad_velocity", gradient_size, cell, exec);
    fields::FieldStorage<StorageReal, 3, Exec> grad_temperature("grad_temperature", gradient_size, cell, exec);
    std::optional<Solver::GradientPack> gradients;
    if (needs_gradients)
        gradients = fields::pack(grad_pressure.view(), grad_velocity.view(), grad_temperature.view());

    io::solver_fields::Step initial_step;
    const auto& initial = config.initial;
    if (initial.snapshot.empty()) {
        constexpr auto invalid = "Flow: initial state is unrepresentable";
        const flow::Primitive<Real, true> reference{
            compute_value(initial.pressure, invalid),
            {compute_value(initial.velocity[0], invalid), compute_value(initial.velocity[1], invalid),
             compute_value(initial.velocity[2], invalid)},
            compute_value(initial.temperature, invalid)};
        const InitialField<Real> sample{options.problem, reference};
        const auto centroids = mesh_view.geometry;
        fs::initialize_from_primitive(exec, conserved, primitives, gas, KOKKOS_LAMBDA(std::size_t index) {
            return sample(static_cast<Real>(centroids.cell_centroid_x(index)),
                          static_cast<Real>(centroids.cell_centroid_y(index)),
                          static_cast<Real>(centroids.cell_centroid_z(index)));
        });
    } else {
        initial_step = initialize_from_snapshot(exec, initial.snapshot, block, comm, conserved, primitives, gas);
    }

    Solver solver(host, mesh_view, connectivity.view(), geometry.view(), device.halo_plan(),
                  conserved, primitives, gradients, gas, properties, settings, comm, exec);

    const bool root = comm.rank() == 0;
    const char* flow_name = config.viscous_enabled ? "navier_stokes" : "euler";

    if (root && options.verbosity != Verbosity::quiet) {
        std::fwrite(krona::banner::banner.data(), 1, krona::banner::banner.size(), stderr);
        std::fprintf(stderr, "%s: cells=%llu ranks=%d backend=%s CFL=%.6g physics=%s\n",
                     program, static_cast<unsigned long long>(host.n_cells_g), comm.size(), Exec::name(),
                     config.pseudo_time.cfl, flow_name);
    }
    if (options.verbosity != Verbosity::quiet && config.reconstruction.method == ct::ReconstructionMethod::Quadratic) {
        auto degrees = solver.quadratic_degree_counts();
        for (auto& count : degrees) count = mpi::allreduce<mpi::Reduction::sum>(comm, count);
        if (root)
            std::fprintf(stderr, "KRONA %s: stencil degrees: constant=%zu linear=%zu quadratic=%zu\n",
                         program, degrees[0], degrees[1], degrees[2]);
    }

    const auto observe = [&](int index, const fs::IterationResult& iteration) {
        if (settings.measure_iteration_time) report_iteration(index, iteration, comm);
    };
    const std::string final_name = std::string{flow_name} + ".h5";
    if (!settings.time) {
        const auto result = solver.solve_steady(boundary, observe);
        if (write_output)
            write_solution(exec, output_directory / final_name, primitives, conserved, block,
                           {static_cast<std::uint64_t>(result.updates), 0, 0}, comm);
        if (root)
            std::fprintf(stderr, "KRONA %s: %s after %d updates, spatial residual %.9e -> %.9e\n",
                         program, result.converged ? "converged" : "iteration limit reached", result.updates,
                         result.initial_residual, result.final_residual);
        return EXIT_SUCCESS;
    }

    const bool restarting = initial_step.dt > 0;
    const std::uint64_t start_step = restarting ? initial_step.step : 0;
    const auto steps = static_cast<std::uint64_t>(config.steps);
    mpi::require(steps <= std::numeric_limits<std::uint64_t>::max() - start_step,
                 "Flow: physical snapshot index overflow");
    solver.initialize_history(restarting ? initial_step.time : 0.0);

    const auto every = static_cast<std::uint64_t>(config.output_every);
    std::uint64_t limited_steps = 0;
    for (std::uint64_t index = 0; index < steps; ++index) {
        const auto accepted = start_step + index + 1;
        if (root && settings.measure_iteration_time)
            std::fprintf(stderr, "KRONA %s: physical step %llu\n", program,
                         static_cast<unsigned long long>(accepted));
        const auto step = solver.advance(boundary, observe);
        const auto& result = step.solve;
        if (!result.converged) ++limited_steps;
        if (root && options.verbosity != Verbosity::quiet) {
            std::fprintf(stderr,
                         "KRONA %s: accepted step=%llu time=%.17g scheme=%s, %s after %d updates, residual %.9e -> %.9e\n",
                         program, static_cast<unsigned long long>(accepted), step.time,
                         step.scheme == ct::TimeScheme::Bdf2 ? "bdf2" : "backward_euler",
                         result.converged ? "converged" : "iteration limit reached", result.updates,
                         result.initial_residual, result.final_residual);
        }
        const bool final = index + 1 == steps;
        if (write_output && (final || (every > 0 && accepted % every == 0))) {
            const auto name = every > 0 ? "step_" + std::to_string(accepted) + ".h5" : final_name;
            write_solution(exec, output_directory / name, primitives, conserved, block,
                           {accepted, step.time, settings.time->dt}, comm);
        }
    }
    if (root)
        std::fprintf(stderr, "KRONA %s: completed %d physical step(s) at t=%.17g, %llu accepted at the iteration limit\n",
                     program, config.steps, solver.time(), static_cast<unsigned long long>(limited_steps));
    return EXIT_SUCCESS;
}

} // namespace

int run(int argc, char* const* argv, mpi::CommView comm) noexcept {
    return mpi::guarded([&] {
        ParseResult parsed;
        if (comm.rank() == 0) parsed = parse_arguments(argc, argv);
        int action = static_cast<int>(parsed.action);
        mpi::broadcast(comm, action);
        if (action == static_cast<int>(CliAction::help)) {
            if (comm.rank() == 0) usage(stdout);
            return EXIT_SUCCESS;
        }
        if (action == static_cast<int>(CliAction::error)) {
            if (comm.rank() == 0) print_error(parsed, stderr);
            return EXIT_FAILURE;
        }
        broadcast_options(parsed.options, comm);

        const linalg::Runtime runtime(comm);
        return mpi::guarded([&] { return solve(parsed.options, comm); });
    });
}

} // namespace krona::apps::flow_solver
