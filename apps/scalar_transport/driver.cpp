#include "driver.hpp"
#include "cli.hpp"
#include "velocity.hpp"

#include <krona/boundary/scalar/tabulated_config.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/solvers/scalar/solver.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
#include <krona/transport/balance/providers.hpp>

#include "../field_snapshot.hpp"
#include "../krona.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace krona::apps::scalar_transport {
namespace {

namespace bc = boundary::scalar;
namespace scalar_solver = solvers::scalar;
namespace ts = transport::scalar;
namespace tt = transport::transient;
namespace grad = numerics::gradient;
namespace field_io = io::solver_fields;

using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Clock = std::chrono::steady_clock;

void broadcast_options(Options& options, mpi::CommView comm) {
    auto verbosity = static_cast<int>(options.verbosity);
    mpi::broadcast(comm, verbosity);
    toml_config::broadcast(options.mesh, comm);
    toml_config::broadcast(options.config, comm);
    toml_config::broadcast(options.boundary, comm);
    toml_config::broadcast(options.output_directory, comm);
    toml_config::broadcast(options.field, comm);
    options.verbosity = static_cast<Verbosity>(verbosity);
}

linalg::SolverOptions solver_options(const ts::LinearOptions& input) {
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

/// @brief Stages the numerical field on the host and writes its owned values.
template<class Field>
void write_solution(std::string_view name, Field owned_field, field_io::Step step,
                    const std::filesystem::path& output_path,
                    const io::solver_mesh::BlockLayout& block, mpi::CommView comm) {
    const auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, owned_field);
    const std::span<const typename Field::non_const_value_type> solution{values.data(), values.extent(0)};
    const std::array output{field_io::WriteField{name, field_io::Location::OwnedCells, 1, solution}};
    field_io::export_fields_hdf5(output_path, block, comm, step, output);
}

int solve(const Options& options, mpi::CommView comm) {
    const auto start = Clock::now();
    const bool verbose = comm.rank() == 0 && options.verbosity != Verbosity::quiet;
    const bool detailed = comm.rank() == 0 && options.verbosity == Verbosity::detailed;
    
    const auto config = ts::read_config(options.config, options.field, comm);
    const auto bc_config = bc::read_config(options.boundary, options.field, comm);
    
    const bool steady = config.time_scheme == ts::TimeScheme::Steady;
    const bool gradients_needed = config.needs_gradients();

    const auto output_directory = options.output_directory.empty()
        ? config.output.directory : std::filesystem::path{options.output_directory};
    const bool write_output = !output_directory.empty();

    const Real density = static_cast<Real>(config.density);
    const Real diffusion_coefficient = static_cast<Real>(config.diffusion);
    mpi::require(std::isfinite(density) && density > 0 &&
                 (!config.diffusion_enabled || (std::isfinite(diffusion_coefficient) && diffusion_coefficient > 0)),
                 "Scalar transport: physics or step controls are unrepresentable in ComputeReal");

    mpi::require(std::abs(config.source) <= std::numeric_limits<Real>::max(),
                 "Scalar transport: source is unrepresentable");
    const transport::balance::UniformSource<Real> source{static_cast<Real>(config.source)};

    const Exec exec;
    io::solver_mesh::BlockLayout block;
    const auto host = io::solver_mesh::import_mesh_hdf5(options.mesh, comm, block);
    mpi::require(host.n_cells_g > 0, "Scalar transport: solver mesh must contain cells");
    if (write_output) create_snapshot_directory(output_directory, comm);

    if (verbose) {
        std::fwrite(krona::banner::banner.data(), 1, krona::banner::banner.size(), stderr);
        std::fprintf(stderr,
                    "scalar_transport: field=%s cells=%llu ranks=%d backend=%s\n",
                    config.field.c_str(),
                    static_cast<unsigned long long>(host.n_cells_g),
                    comm.size(),
                    Exec::name());
    }

    // Attach only the additional face metrics used by the selected operators.
    using mesh::AuxConnType;
    using mesh::AuxGeomType;
    auto geometry_mask = AuxGeomType::None;
    if (config.diffusion_enabled)
        geometry_mask = geometry_mask | AuxGeomType::FaceNormalDistance | AuxGeomType::FaceAreaOverNormalDistance;
    if (config.nonorthogonal_correction)
        geometry_mask = geometry_mask | AuxGeomType::FaceInterpolationWeights | AuxGeomType::FaceNonOrthogonalityVector;
    if (gradients_needed) 
        geometry_mask = geometry_mask | grad::requirements(config.gradient).geometry;
    
    const auto host_conn = mesh::host::build_aux_connectivity(host, AuxConnType::CellFaces);
    const auto host_geom = mesh::host::build_aux_geometry(host, geometry_mask);
    const mesh::device::MeshStorage device(host, {}, exec);
    const mesh::device::AuxConnectivityStorage connectivity(host_conn, exec);
    const mesh::device::AuxGeometryStorage geometry(host_geom, exec);
    const auto m = device.view();
    const std::size_t owned = static_cast<std::size_t>(m.sizes.n_own);
    const std::size_t cells = static_cast<std::size_t>(m.sizes.n_cells);

    const boundary::BoundaryLayout<Exec, Real> layout(host, m, exec);
    bc::TabulatedManager<Exec, Real> boundary(layout);
    bc::configure_tabulated(boundary, bc_config, host, comm);
    boundary.finalize();

    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{diffusion_coefficient}};
    const auto flux = make_mass_flux(exec, config.velocity, density, boundary.catalog(),
                                    m.sizes.n_inner_faces, m.sizes.n_faces);

    const auto field_size = config.needs_boundary_samples() ? boundary.required_field_size() : cells;
    const auto location = config.needs_boundary_samples() ? fields::FieldLocation::CellExtnd : fields::FieldLocation::Cell;
    fields::FieldStorage<StorageReal, 1, Exec> phi(config.field, field_size, location, exec);
    
    const auto q = phi.view().component(0);
    const auto q_owned = Kokkos::subview(q, std::pair<std::size_t, std::size_t>{0, owned});

    const auto& initial = config.initial;
    field_io::Step initial_step;
    if (!initial.snapshot.empty()) {
        auto values = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, q_owned);
        mpi::require(values.extent(0) == 0 || values.span_is_contiguous(),
                     "Scalar transport: initial snapshot buffer is not contiguous");
        const std::array fields{InitialSnapshotField<StorageReal>{config.field, 1, {values.data(), owned}}};
        initial_step = read_initial_snapshot<StorageReal>(initial.snapshot, block, comm, fields);
        Kokkos::deep_copy(exec, q_owned, values);
        exec.fence("scalar transport: initial snapshot ready");
    } else {
        const auto value = initial.value.value_or(0.0);
        mpi::require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<StorageReal>::max(),
                     "Scalar transport: initial value is unrepresentable");
        Kokkos::deep_copy(exec, q_owned, static_cast<StorageReal>(value));
    }

    scalar_solver::Options solver_config;
    solver_config.convection = config.convection_enabled;
    solver_config.diffusion = config.diffusion_enabled;
    solver_config.nonorthogonal_correction = config.nonorthogonal_correction;
    solver_config.diffusion_geometry = {config.require_orthogonal, config.orthogonality_tolerance};
    solver_config.gradient = config.gradient;
    solver_config.reconstruction = config.reconstruction;
    solver_config.convection_quadrature = config.convection_quadrature;
    solver_config.time_scheme = config.time_scheme;
    solver_config.time_step = config.time_step;
    solver_config.outer = config.outer;
    solver_config.linear = solver_options(config.linear);

    scalar_solver::Solver<Exec, Real> solver(host, m, connectivity.view(), geometry.view(),
                                           device.halo_plan(), phi.view(), solver_config, comm, exec);
    if (config.reconstruction.method == ts::ReconstructionMethod::Quadratic) {
        auto counts = solver.quadratic_degree_counts();
        for (auto& count : counts) count = mpi::allreduce<mpi::Reduction::sum>(comm, count);
        if (comm.rank() == 0)
            std::fprintf(stderr, "KRONA scalar_transport: stencil degrees: constant=%zu linear=%zu quadratic=%zu\n",
                         counts[0], counts[1], counts[2]);
    }
    const tt::DensityVolumeMass mass{m.geometry.cell_volume, density};
    const int steps = steady ? 1 : config.steps;
    const auto start_step = !steady && initial_step.dt > 0 ? initial_step.step : 0;
    mpi::require(start_step <= std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(steps),
                 "Scalar transport: step counter exhausted");
    Real time = 0;
    if (!steady) {
        mpi::require(std::abs(initial_step.time) <= std::numeric_limits<Real>::max(),
                     "Scalar transport: initial time is unrepresentable");
        time = static_cast<Real>(initial_step.time);
        solver.initialize_history(mass, time);
    }
    const bool periodic = !steady && config.output.every > 0;
    const double dt = steady ? 0 : static_cast<double>(static_cast<Real>(config.time_step));
    for (int step = 0; step < steps; ++step) {
        const auto result = steady ? solver.solve_steady(boundary, flux, law, source)
                                   : solver.advance(boundary, flux, law, mass, source);
        time = result.time;
        const auto accepted = start_step + static_cast<std::uint64_t>(step + 1);
        if (detailed) {
            const auto updates = result.linear_iterations.size();
            for (std::size_t outer = 0; outer < updates; ++outer)
                std::fprintf(stderr, "  step=%llu outer=%zu linear=%d\n",
                    static_cast<unsigned long long>(accepted), outer + 1, result.linear_iterations[outer]);
            std::fprintf(stderr, "  accepted step=%llu t=%.8g outer=%zu\n",
                         static_cast<unsigned long long>(accepted), static_cast<double>(time), updates);
        }

        const bool final_step = step + 1 == steps;
        const bool write = write_output &&
            (final_step || (periodic && accepted % static_cast<std::uint64_t>(config.output.every) == 0));
        if (write) {
            const auto name = periodic ? "step_" + std::to_string(accepted) + ".h5" : "scalar.h5";
            const field_io::Step saved{steady ? 0 : accepted, static_cast<double>(time), dt};
            write_solution(config.field, q_owned, saved, output_directory / name, block, comm);
        }
    }

    if (verbose)
        std::fprintf(stderr, "KRONA scalar_transport: completed %d step(s) at t=%.8g in %.3f s.\n",
            steps, static_cast<double>(time), std::chrono::duration<double>(Clock::now()-start).count());
    return EXIT_SUCCESS;
}

} // namespace

int run(int argc, char* const* argv, mpi::CommView comm) noexcept {
    return mpi::guarded([&] {
        mpi::require(!comm.is_null(), "Scalar transport app requires a live communicator");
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

} // namespace krona::apps::scalar_transport
