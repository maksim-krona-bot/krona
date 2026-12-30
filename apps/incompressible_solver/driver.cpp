#include "driver.hpp"
#include "cli.hpp"
#include "snapshot.hpp"
#include "temperature.hpp"
#include "turbulence.hpp"

#include <krona/solvers/turbulence/spalart_allmaras.hpp>
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>
#include "../krona.hpp"

#include <krona/boundary/physical/tabulated_config.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/solvers/incompressible/solver.hpp>
#include <krona/transport/balance/providers.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>

namespace krona::apps::incompressible_solver {
namespace {

namespace si = solvers::incompressible;
namespace ph = boundary::physical;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Scheme = transport::scalar::TimeScheme;
namespace inc = transport::incompressible;

/// @brief Reports already reduced residuals as each SIMPLE iteration finishes on rank zero.
/// @param record Diagnostics of the completed iteration.
void report_iteration(const si::IterationRecord& record) {
    const auto& linear = record.momentum_linear_iterations;
    std::fprintf(stderr,
                 "KRONA %s: SIMPLE iteration %d, momentum=%.9e continuity=%.9e corrected=%.9e "
                 "boundary imbalance=%.9e linear iterations=(%d,%d,%d,%d)\n",
                 program, record.iteration + 1, record.total_momentum_residual, record.continuity_residual,
                 record.post_correction_continuity_residual, record.boundary_mass_imbalance,
                 linear[0], linear[1], linear[2], record.pressure_linear_iterations);
}

/// @brief Reports the stopping decision for a steady solve or one accepted physical step.
/// @param result Completed SIMPLE loop with its iteration history.
void report_result(const si::SolveResult& result) {
    const auto& last = result.history.back();
    std::fprintf(stderr, "%s after %d SIMPLE iterations, momentum=%.9e continuity=%.9e corrected=%.9e\n",
                 result.converged ? "converged" : "iteration limit reached", result.iterations,
                 last.total_momentum_residual, last.continuity_residual, last.post_correction_continuity_residual);
}

/// @brief Builds the local flow fields and runs the selected steady or fixed-step SIMPLE solve.
/// @tparam Model Physical model selecting the isothermal or thermal boundary manager.
/// @param model Constant-density material model.
/// @param config Validated physical data and solver controls.
/// @param options Command-line options agreed by all ranks.
/// @param comm Communicator for the mesh and solver.
/// @return Success after the requested run, including a finite solve at the iteration limit.
template<class Model>
int run_case(Model model, const inc::Configuration& config, const Options& options, mpi::CommView comm) {
    const auto settings = si::make_options(config);
    const auto bc = ph::read_config(options.boundary, comm);
    const auto directory = options.output_directory.empty() ? config.output.directory
                                                            : std::filesystem::path{options.output_directory};
    const std::string final_name = "incompressible.h5";
    const Exec exec;
    io::solver_mesh::BlockLayout block;
    const auto host = io::solver_mesh::import_mesh_hdf5(options.mesh, comm, block);
    mpi::require(host.n_cells_g > 0, "Incompressible flow: solver mesh must contain cells");
    if (!directory.empty()) create_snapshot_directory(directory, comm);

    using mesh::AuxGeomType;
    auto mask = AuxGeomType::FaceNormalDistance | AuxGeomType::FaceAreaOverNormalDistance |
                numerics::gradient::requirements(settings.gradient).geometry;
    if (settings.nonorthogonal_correction)
        mask = mask | AuxGeomType::FaceInterpolationWeights | AuxGeomType::FaceNonOrthogonalityVector;
    auto host_geom = mesh::host::build_aux_geometry(host, mask);
    auto host_conn = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellFaces);
    WallPatches walls;
    if (config.turbulence) walls.prepare(host, host_conn, host_geom, bc, *config.turbulence, comm);
    const mesh::device::MeshStorage device(host, {}, exec);
    const mesh::device::AuxConnectivityStorage connectivity(host_conn, exec);
    const mesh::device::AuxGeometryStorage geometry(host_geom, exec);
    const boundary::BoundaryLayout<Exec, Real> layout(host, device.view(), exec);
    ph::TabulatedManager<Model, Exec, Real> boundary(layout, model);
    ph::configure_tabulated(boundary, bc, host, comm);
    boundary.finalize();

    using fields::FieldLocation;
    const auto size = layout.required_field_size();
    fields::FieldStorage<StorageReal, 3, Exec> velocity("velocity", size, FieldLocation::CellExtnd, exec);
    fields::FieldStorage<StorageReal, 1, Exec> pressure("pressure", size, FieldLocation::CellExtnd, exec);
    fields::FieldStorage<StorageReal, 9, Exec> grad_u("velocity_gradient", size, FieldLocation::CellExtnd, exec);
    fields::FieldStorage<StorageReal, 3, Exec> grad_p("pressure_gradient", size, FieldLocation::CellExtnd, exec);
    fields::FieldStorage<StorageReal, 1, Exec> mass_flux("mass_flux", static_cast<std::size_t>(host.n_faces), FieldLocation::Face, exec);
    const auto u = velocity.view();
    const auto p = pressure.view();
    std::optional<fields::FieldStorage<StorageReal, 1, Exec>> temperature;
    std::optional<fields::FieldStorage<StorageReal, 3, Exec>> grad_t;
    std::optional<si::ThermalCoupling<>::Field> t;
    if constexpr (Model::thermal) {
        temperature.emplace("temperature", size, FieldLocation::CellExtnd, exec);
        grad_t.emplace("temperature_gradient", size, FieldLocation::CellExtnd, exec);
        t = temperature->view();
    }
    const transport::UniformCoefficient<Real> viscosity{config.dynamic_viscosity};
    std::optional<solvers::turbulence::SpalartAllmaras<>> sa;
    std::optional<decltype(pressure.view())> q;
    if (config.turbulence) {
        const auto& input = *config.turbulence;
        solvers::turbulence::Options controls;
        controls.scalar = si::make_scalar_options(config, input);
        controls.relative_tolerance = input.relative_tolerance;
        controls.absolute_tolerance = input.absolute_tolerance;
        sa.emplace(host, device.view(), connectivity.view(), geometry.view(), device.halo_plan(),
                   viscosity, controls, comm, exec);
        q = sa->variable();
    }
    const auto initial = initialize_fields(exec, config.initial, block, comm, p, u, t, q);
    si::SimpleSolver<Exec, Real> solver(host, device.view(), connectivity.view(), geometry.view(),
                                        device.halo_plan(), u, p, grad_u.view(), grad_p.view(), mass_flux.view(),
                                        settings, comm, exec);
    std::optional<si::ThermalCoupling<>> energy;
    if constexpr (Model::thermal)
        energy.emplace(host, device.view(), connectivity.view(), geometry.view(), device.halo_plan(),
                       *t, grad_t->view(), mass_flux.view(), si::make_thermal_options(config), settings, comm, exec);
    const auto& f = config.body_force;
    const transport::balance::UniformSource<math::Vector3<Real>> force{{f[0], f[1], f[2]}};

    const bool root = comm.rank() == 0;
    const bool verbose = root && options.verbosity != Verbosity::quiet;
    const bool detailed = root && options.verbosity == Verbosity::detailed;
    if (verbose) {
        std::fwrite(banner::banner.data(), 1, banner::banner.size(), stderr);
        std::fprintf(stderr, "%s: cells=%llu ranks=%d backend=%s rho=%.8g mu=%.8g\n", program,
                     static_cast<unsigned long long>(host.n_cells_g), comm.size(), Exec::name(),
                     settings.density, static_cast<double>(config.dynamic_viscosity));
    }
    if (detailed) solver.set_iteration_observer([&sa](const si::IterationRecord& record) {
        report_iteration(record);
        if (sa) {
            const auto& update = sa->history().back();
            std::fprintf(stderr, "KRONA %s: nu_tilde=%.9e linear iterations=%d\n", program,
                         static_cast<double>(update.residual), update.linear_iterations);
        }
    });

    // Use the same choice of material for steady runs and every physical step.
    const auto with_material = [&](const auto& solve_flow) {
        if (!sa) return solve_flow(viscosity);
        const auto& input = *config.turbulence;
        const auto patches = transport::turbulence::sa::boundary_view(
            boundary, input.inlet.value_or(Real{0}), BackflowProfile{input.backflow});
        return solve_flow(si::CoupledTransport{*sa, patches});
    };

    // Each energy solve uses the corrected mass flux of the just completed flow solve.
    const auto update_temperature = [&](Real time) {
        if constexpr (Model::thermal) {
            solve_temperature(*energy, settings.time_scheme, boundary, *config.thermal, *t, time,
                              options.verbosity, comm, exec);
        }
    };

    std::optional<TurbulenceOutput> diagnostics;
    SnapshotWriter snapshot(exec, block);
    if (!directory.empty()) {
        snapshot.add_field("pressure", p);
        snapshot.add_field("velocity", u);
        if constexpr (Model::thermal) snapshot.add_field("temperature", *t);
        if (sa) {
            snapshot.add_field("nu_tilde", *q);
            diagnostics.emplace(exec, host, walls, snapshot);
            if (config.output.gradients) snapshot.add_field("nu_tilde_gradient", sa->gradient());
        }
        if (config.output.gradients) {
            snapshot.add_field("pressure_gradient", grad_p.view());
            snapshot.add_field("velocity_gradient", grad_u.view());
            if constexpr (Model::thermal) snapshot.add_field("temperature_gradient", grad_t->view());
        }
    }

    const auto save = [&](const std::filesystem::path& path, io::solver_fields::Step step) {
        if (diagnostics)
            diagnostics->refresh(device.view(), geometry.view(), grad_u.view(), sa->eddy_viscosity(),
                                 static_cast<Real>(settings.density), config.dynamic_viscosity);
        snapshot.write(path, step, comm);
    };

    if (settings.time_scheme == Scheme::Steady) {
        const auto result = with_material([&](const auto& material) {
            return solver.solve_steady(boundary, material, force);
        });
        update_temperature(Real{0});
        if (!directory.empty())
            save(directory / final_name, {static_cast<std::uint64_t>(result.iterations), 0, 0});
        if (root) {
            std::fprintf(stderr, "KRONA %s: ", program);
            report_result(result);
        }
        return EXIT_SUCCESS;
    }

    const auto steps = static_cast<std::uint64_t>(config.steps);
    const auto offset = restart_offset(initial, steps);
    const auto every = static_cast<std::uint64_t>(config.output.every);
    const double start = initial.dt > 0 ? initial.time : 0.0;
    mpi::require(std::abs(start) <= std::numeric_limits<Real>::max(),
                 "Incompressible flow: initial time is unrepresentable");
    Real time = static_cast<Real>(start);
    solver.initialize_history(boundary, time);
    if constexpr (Model::thermal) energy->initialize_history(time);
    int limited = 0;
    for (std::uint64_t i = 0; i < steps; ++i) {
        const auto accepted = offset + i + 1;
        if (detailed)
            std::fprintf(stderr, "KRONA %s: physical step %llu\n", program, static_cast<unsigned long long>(accepted));
        const auto step = with_material([&](const auto& material) {
            return solver.advance(boundary, material, force);
        });
        time = step.time;
        update_temperature(time);
        if (!step.solve.converged) ++limited;
        if (verbose) {
            std::fprintf(stderr, "KRONA %s: accepted step=%llu time=%.17g scheme=%s, ", program,
                         static_cast<unsigned long long>(accepted), static_cast<double>(time),
                         step.scheme == Scheme::Bdf2 ? "bdf2" : "backward_euler");
            report_result(step.solve);
        }
        const auto path = snapshot_path(directory, final_name, every, accepted, i + 1 == steps);
        if (!path.empty())
            save(path, {accepted, static_cast<double>(time), settings.time_step});
    }
    if (root)
        std::fprintf(stderr, "KRONA %s: completed %d physical step(s) at t=%.17g, %d accepted at the iteration limit\n",
                     program, config.steps, static_cast<double>(time), limited);
    return EXIT_SUCCESS;
}

/// @brief Selects the physical boundary model once for the whole calculation.
/// @param options Command-line arguments.
/// @param comm Solver communicator.
/// @return Collective process status.
int solve(const Options& options, mpi::CommView comm) {
    const auto config = inc::read_config(options.config, comm);
    mpi::require(config.density <= std::numeric_limits<Real>::max(),
                 "Incompressible flow: density is unrepresentable");
    const auto rho = static_cast<Real>(config.density);
    if (config.thermal) {
        const Real capacity = rho * config.thermal->heat_capacity;
        mpi::require(std::isfinite(capacity) && capacity > Real{0},
                     "Incompressible flow: volumetric heat capacity is unrepresentable");
        using Model = ph::Incompressible<thermodynamics::ThermalConstantDensity<Real>, true>;
        return run_case(Model{{rho, config.thermal->heat_capacity}}, config, options, comm);
    }
    using Model = ph::Incompressible<thermodynamics::ConstantDensity<Real>, false>;
    return run_case(Model{{rho}}, config, options, comm);
}

} // namespace

int run(int argc, char* const* argv, mpi::CommView comm) noexcept {
    return solver_cli::run(argc, argv, comm, cli, solve);
}

} // namespace krona::apps::incompressible_solver
