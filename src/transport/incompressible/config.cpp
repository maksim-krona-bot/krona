#include <krona/transport/incompressible/config.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/toml_config/toml.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace krona::transport::incompressible {
namespace {

using Quadrature = numerics::face_quadrature::Scheme;
using numerics::reconstruction::CellLimiter;
using numerics::reconstruction::RatioLimiter;
using toml_config::TomlReader;

/// @brief Converts a finite TOML number after checking the range of the destination type.
/// @tparam Real Floating-point type used by the configured field or provider.
/// @tparam Value Floating-point type returned by the TOML reader.
/// @param value Finite number from the TOML reader.
/// @param field Setting name for the diagnostic.
/// @param reader Reports values outside the destination type's range.
/// @return Converted value.
template<class Real, class Value>
Real checked_real(Value value, std::string_view field, const TomlReader& reader) {
    if (std::abs(value) > std::numeric_limits<Real>::max())
        reader.error(std::string{field} + " is out of range for the configured precision");
    return static_cast<Real>(value);
}

/// @brief Reads a Cartesian vector after checking each component's range.
/// @tparam Real Floating-point type used by the configured field or provider.
/// @param table Parent table.
/// @param key Name of the vector setting.
/// @param reader Reads and validates the setting.
/// @return Cartesian vector in the destination type.
template<class Real>
std::array<Real, 3> read_vector(const toml::table& table, std::string_view key, const TomlReader& reader) {
    const auto values = reader.vector(table, key);
    return {checked_real<Real>(values[0], key, reader),
            checked_real<Real>(values[1], key, reader),
            checked_real<Real>(values[2], key, reader)};
}

/// @brief Reads the cell gradient method and its numerical controls.
/// @param options Cell gradient options to populate.
/// @param table Gradient settings.
/// @param reader Reads and validates the table.
void read_gradient(numerics::gradient::Options& options, const toml::table& table, const TomlReader& reader) {
    reader.check_keys(table, {"method", "interpolation", "pivot_tolerance"}, "flow.numerics.gradient");
    using numerics::gradient::Scheme;
    using numerics::gradient::Interpolation;
    options.scheme = reader.choice(table, "method", options.scheme, {
        {"green_gauss_cell", Scheme::GreenGaussCell}, {"green_gauss_face", Scheme::GreenGaussFace},
        {"least_squares_face", Scheme::LeastSquaresFace}});
    options.interpolation = reader.choice(table, "interpolation", options.interpolation, {
        {"arithmetic", Interpolation::Arithmetic}, {"auxiliary_weights", Interpolation::AuxiliaryWeights}});
    options.pivot_tolerance = reader.number(table, "pivot_tolerance", options.pivot_tolerance);
    if (!(options.pivot_tolerance > 0 && options.pivot_tolerance < 1))
        reader.error("flow.numerics.gradient.pivot_tolerance must be in (0, 1)");
}

/// @brief Reads reconstruction controls for momentum and coupled scalar equations.
/// @param options Reconstruction options to populate.
/// @param table Reconstruction settings.
/// @param reader Reads and validates the table.
/// @param section Full section name for diagnostics.
void read_reconstruction(numerics::reconstruction::Options& options, const toml::table& table,
                         const TomlReader& reader, const std::string& section) {
    reader.check_keys(table, {"method", "cell_limiter", "kappa", "tvd_limiter", "skew_correction",
                              "regularization"}, section);

    using Method = numerics::reconstruction::Method;
    options.method = reader.choice(table, "method", options.method, {
        {"first_order", Method::FirstOrder}, {"linear", Method::Linear}, {"muscl_kappa", Method::MusclKappa},
        {"tvd", Method::Tvd}, {"quadratic", Method::Quadratic}});
    options.cell_limiter = reader.choice(table, "cell_limiter", options.cell_limiter, {
        {"none", CellLimiter::None}, {"barth_jespersen", CellLimiter::BarthJespersen},
        {"venkatakrishnan", CellLimiter::Venkatakrishnan}});
    options.tvd_limiter = reader.choice(table, "tvd_limiter", options.tvd_limiter, {
        {"minmod", RatioLimiter::Minmod}, {"superbee", RatioLimiter::Superbee},
        {"monotonized_central", RatioLimiter::MonotonizedCentral}, {"van_leer", RatioLimiter::VanLeer},
        {"van_albada", RatioLimiter::VanAlbada}, {"koren", RatioLimiter::Koren}});
    options.kappa = reader.number(table, "kappa", options.kappa);
    options.skew_correction = reader.boolean(table, "skew_correction", options.skew_correction);
    options.regularization = reader.number(table, "regularization", options.regularization);

    if (options.kappa < -1 || options.kappa > 1)
        reader.error(section + ".kappa must be in [-1, 1]");
    if (options.regularization < 0)
        reader.error(section + ".regularization must be nonnegative");
    if (table.contains("kappa") && options.method != Method::MusclKappa)
        reader.error(section + ".kappa requires muscl_kappa");
    if (table.contains("tvd_limiter") && options.method != Method::Tvd)
        reader.error(section + ".tvd_limiter requires tvd");
    if (table.contains("skew_correction") && options.method != Method::MusclKappa && options.method != Method::Tvd)
        reader.error(section + ".skew_correction requires muscl_kappa or tvd");
    if (table.contains("regularization") && options.cell_limiter != CellLimiter::Venkatakrishnan)
        reader.error(section + ".regularization requires venkatakrishnan");
    if (options.cell_limiter != CellLimiter::None && !options.reconstructs())
        reader.error(section + ".cell_limiter requires a high-order reconstruction");
}

/// @brief Reads the spatial schemes used by the predictor and Poisson solve.
/// @param options SIMPLE options to populate.
/// @param table Numerical settings.
/// @param reader Reads and validates the table.
void read_numerics(solvers::incompressible::Options& options, const toml::table& table, const TomlReader& reader) {
    reader.check_keys(table, {"convection", "diffusion", "reconstruction", "gradient"}, "flow.numerics");
    const auto& convection = reader.table(table, "convection");
    reader.check_keys(convection, {"enabled", "quadrature"}, "flow.numerics.convection");
    options.convection = reader.boolean(convection, "enabled", options.convection);
    options.convection_quadrature = reader.choice(
        convection, "quadrature", options.convection_quadrature, {{"centroid", Quadrature::Centroid}});

    const auto& diffusion = reader.table(table, "diffusion");
    reader.check_keys(diffusion, {"nonorthogonal_correction", "nonorthogonal_correctors", "require_orthogonal",
                                   "orthogonality_tolerance"}, "flow.numerics.diffusion");
    options.nonorthogonal_correction =
        reader.boolean(diffusion, "nonorthogonal_correction", options.nonorthogonal_correction);
    options.nonorthogonal_correctors =
        reader.integer(diffusion, "nonorthogonal_correctors", options.nonorthogonal_correctors);
    if (options.nonorthogonal_correctors < 0 ||
        options.nonorthogonal_correctors == std::numeric_limits<decltype(options.nonorthogonal_correctors)>::max())
        reader.error("flow.numerics.diffusion.nonorthogonal_correctors must be nonnegative and leave room for the initial Poisson pass");
    if (options.nonorthogonal_correctors > 0 && !options.nonorthogonal_correction)
        reader.error("flow.numerics.diffusion.nonorthogonal_correctors requires nonorthogonal_correction");

    auto& geometry = options.diffusion_geometry;
    geometry.require_orthogonal = reader.boolean(diffusion, "require_orthogonal", !options.nonorthogonal_correction);
    geometry.orthogonality_tolerance = reader.number(diffusion, "orthogonality_tolerance", geometry.orthogonality_tolerance);
    if (geometry.orthogonality_tolerance < 0 || geometry.orthogonality_tolerance >= 1)
        reader.error("flow.numerics.diffusion.orthogonality_tolerance must be in [0, 1)");

    read_reconstruction(options.reconstruction, reader.table(table, "reconstruction"), reader,
                        "flow.numerics.reconstruction");
    if (!options.convection && options.reconstruction.reconstructs())
        reader.error("flow.numerics.reconstruction requires enabled momentum convection");
    read_gradient(options.gradient, reader.table(table, "gradient"), reader);
}

/// @brief Reads optional Trilinos overrides used by either linear solve.
/// @param options Backend overrides to populate.
/// @param table Trilinos settings for one solve.
/// @param reader Reads and validates the table.
/// @param section Full table name for diagnostics.
void read_trilinos(linalg::TrilinosOptions& options, const toml::table& table, const TomlReader& reader,
                   const std::string& section) {
    reader.check_keys(table, {"orthogonalization", "relaxation_type", "relaxation_sweeps",
                               "relaxation_damping", "rbiluk_level_of_fill", "preconditioner_update_every"}, section);
    if (table.contains("orthogonalization"))
        options.orthogonalization = reader.nonempty_string(table, "orthogonalization");
    if (table.contains("relaxation_type"))
        options.relaxation_type = reader.nonempty_string(table, "relaxation_type");
    if (table.contains("relaxation_sweeps"))
        options.relaxation_sweeps = reader.positive_integer(table, "relaxation_sweeps", 1);
    if (table.contains("relaxation_damping")) {
        const auto damping = reader.number(table, "relaxation_damping");
        if (!(damping > 0)) reader.error(section + ".relaxation_damping must be positive");
        options.relaxation_damping = damping;
    }
    if (table.contains("rbiluk_level_of_fill")) {
        const auto fill = reader.integer(table, "rbiluk_level_of_fill", 0);
        if (fill < 0) reader.error(section + ".rbiluk_level_of_fill must be nonnegative");
        options.rbiluk_level_of_fill = fill;
    }
    options.preconditioner_update_every =
        reader.positive_integer(table, "preconditioner_update_every", options.preconditioner_update_every);
}

/// @brief Reads one linear solver while preserving its defaults for omitted keys.
/// @param options Linear solver options to populate.
/// @param table Settings for one solve.
/// @param reader Reads and validates the table.
/// @param section Full table name for diagnostics.
void read_linear(linalg::SolverOptions& options, const toml::table& table, const TomlReader& reader,
                 const std::string& section) {
    reader.check_keys(table, {"method", "preconditioner", "absolute_tolerance", "relative_tolerance",
                               "maximum_iterations", "restart_length", "verify_residual", "side", "trilinos"}, section);
    options.method = reader.nonempty_string(table, "method", options.method);
    options.preconditioner = reader.nonempty_string(table, "preconditioner", options.preconditioner);
    options.absolute_tolerance = reader.number(table, "absolute_tolerance", options.absolute_tolerance);
    if (table.contains("relative_tolerance"))
        options.relative_tolerance = reader.number(table, "relative_tolerance");
    options.maximum_iterations = reader.integer(table, "maximum_iterations", options.maximum_iterations);
    options.restart_length = reader.positive_integer(table, "restart_length", options.restart_length);
    options.verify_residual = reader.boolean(table, "verify_residual", options.verify_residual);
    using Side = linalg::PreconditioningSide;
    options.side = reader.choice(table, "side", options.side, {
        {"automatic", Side::Automatic}, {"left", Side::Left}, {"right", Side::Right}});

    if (options.absolute_tolerance < 0)
        reader.error(section + ".absolute_tolerance must be nonnegative");
    if (options.relative_tolerance) {
        const auto relative = *options.relative_tolerance;
        if (relative < 0 || relative >= 1 || (relative == 0 && options.absolute_tolerance == 0))
            reader.error(section + " requires relative_tolerance in [0, 1) and at least one positive tolerance");
    }
    if (options.maximum_iterations < 0)
        reader.error(section + ".maximum_iterations must be nonnegative");

    read_trilinos(options.trilinos, reader.table(table, "trilinos"), reader, section + ".trilinos");
}

/// @brief Reads the outer SIMPLE loop and its stopping criteria.
/// @param options SIMPLE options to populate.
/// @param table Outer iteration settings.
/// @param reader Reads and validates the table.
void read_simple(solvers::incompressible::Options& options, const toml::table& table, const TomlReader& reader) {
    reader.check_keys(table, {"velocity_relaxation", "pressure_relaxation", "maximum_iterations",
                               "momentum_tolerance", "continuity_tolerance", "absolute_tolerance",
                               "extrapolate_inlet_pressure"}, "flow.simple");
    options.velocity_relaxation = reader.number(table, "velocity_relaxation", options.velocity_relaxation);
    options.pressure_relaxation = reader.number(table, "pressure_relaxation", options.pressure_relaxation);
    options.max_iterations = reader.positive_integer(table, "maximum_iterations", options.max_iterations);
    options.momentum_tolerance = reader.number(table, "momentum_tolerance", options.momentum_tolerance);
    options.continuity_tolerance = reader.number(table, "continuity_tolerance", options.continuity_tolerance);
    options.absolute_tolerance = reader.number(table, "absolute_tolerance", options.absolute_tolerance);
    options.extrapolate_inlet_pressure =
        reader.boolean(table, "extrapolate_inlet_pressure", options.extrapolate_inlet_pressure);

    if (!(options.velocity_relaxation > 0 && options.velocity_relaxation <= 1) ||
        !(options.pressure_relaxation > 0 && options.pressure_relaxation <= 1))
        reader.error("flow.simple velocity_relaxation and pressure_relaxation must be in (0, 1]");
    if (options.momentum_tolerance < 0 || options.continuity_tolerance < 0 || options.absolute_tolerance < 0 ||
        (options.absolute_tolerance == 0 && (options.momentum_tolerance == 0 || options.continuity_tolerance == 0)))
        reader.error("flow.simple requires nonnegative tolerances and a positive tolerance for each residual");
}

/// @brief Reads the tolerance and failure policy for pure-Neumann pressure corrections.
/// @param options Compatibility options to populate.
/// @param table Global mass-balance settings.
/// @param reader Reads and validates the table.
void read_compatibility(CompatibilityOptions& options, const toml::table& table,
                        const TomlReader& reader) {
    reader.check_keys(table, {"relative_tolerance", "absolute_tolerance", "fail_on_incompatible"},
                      "flow.compatibility");
    const auto relative = reader.number(table, "relative_tolerance", options.relative_tolerance);
    const auto absolute = reader.number(table, "absolute_tolerance", options.absolute_tolerance);
    constexpr auto limit = std::numeric_limits<AccumulationReal>::max();
    if (relative < 0 || absolute < 0 || relative > limit || absolute > limit)
        reader.error("flow.compatibility tolerances must be nonnegative and representable");
    options.relative_tolerance = static_cast<AccumulationReal>(relative);
    options.absolute_tolerance = static_cast<AccumulationReal>(absolute);
    options.fail_on_incompatible = reader.boolean(table, "fail_on_incompatible", options.fail_on_incompatible);
}

/// @brief Reads the independent tags used by SIMPLE halo exchanges.
/// @param config Flow and coupled equations whose tags must be distinct.
/// @param table Halo tags.
/// @param reader Reads and validates the table.
void read_mpi(Configuration& config, const toml::table& table, const TomlReader& reader) {
    auto& options = config.solver;
    reader.check_keys(table, {"velocity_tag", "pressure_tag", "pressure_correction_tag", "diffusivity_tag",
                              "pressure_gradient_tag", "pressure_correction_gradient_tag", "velocity_derivative_tag",
                              "pressure_pin_tag"}, "flow.mpi");
    options.velocity_tag = reader.integer(table, "velocity_tag", options.velocity_tag);
    options.pressure_tag = reader.integer(table, "pressure_tag", options.pressure_tag);
    options.pressure_correction_tag = reader.integer(table, "pressure_correction_tag", options.pressure_correction_tag);
    options.diffusivity_tag = reader.integer(table, "diffusivity_tag", options.diffusivity_tag);
    options.pressure_gradient_tag = reader.integer(table, "pressure_gradient_tag", options.pressure_gradient_tag);
    options.pressure_correction_gradient_tag =
        reader.integer(table, "pressure_correction_gradient_tag", options.pressure_correction_gradient_tag);
    options.velocity_derivative_tag = reader.integer(table, "velocity_derivative_tag", options.velocity_derivative_tag);
    options.pressure_pin_tag = reader.integer(table, "pressure_pin_tag", options.pressure_pin_tag);

    const auto flow_tags = options.mpi_tags();
    std::vector tags(flow_tags.begin(), flow_tags.end());
    const auto add_tags = [&](const auto& equation, const std::string& name) {
        if (!equation) return;
        const auto field = equation->solver.scalar.field_tag;
        const auto gradient = equation->solver.scalar.gradient_tag;
        if (field < 0 || gradient < 0 || field == gradient)
            reader.error(name + " tags must be nonnegative and distinct");
        for (const auto tag : tags)
            if (tag == field || tag == gradient)
                reader.error(name + " tags must not overlap flow.mpi tags or another equation");
        tags.push_back(field);
        tags.push_back(gradient);
    };
    add_tags(config.thermal, "flow.thermal");
    add_tags(config.turbulence, "flow.turbulence");
    std::sort(tags.begin(), tags.end());
    if (tags.front() < 0 || std::adjacent_find(tags.begin(), tags.end()) != tags.end())
        reader.error("flow.mpi tags must be nonnegative and pairwise distinct");
}

/// @brief Shares the flow time scheme and mesh discretization with a coupled scalar.
/// @param scalar Equation controls to initialize.
/// @param flow SIMPLE controls read from the same case.
void inherit_flow_options(solvers::scalar::Options& scalar, const solvers::incompressible::Options& flow) {
    scalar.time_scheme = flow.time_scheme;
    scalar.time_step = flow.time_step;
    scalar.gradient = flow.gradient;
    scalar.diffusion_geometry = flow.diffusion_geometry;
    scalar.nonorthogonal_correction = flow.nonorthogonal_correction;
}

/// @brief Reads an optional temperature equation after the shared numerical controls.
/// @param config Flow settings with initialized time, mesh and MPI controls.
/// @param flow Parent flow table.
/// @param reader Reads and validates each setting.
void read_thermal(Configuration& config, const toml::table& flow, const TomlReader& reader) {
    const auto& linear = reader.table(flow, "linear_solver");
    const auto& initial = reader.table(flow, "initial");
    if (!flow.contains("thermal")) {
        if (initial.contains("temperature") || linear.contains("temperature"))
            reader.error("temperature settings require [flow.thermal]");
        return;
    }

    auto& thermal = config.thermal.emplace();
    auto& equation = thermal.solver.scalar;
    inherit_flow_options(equation, config.solver);
    const auto& table = reader.table(flow, "thermal");
    reader.check_keys(table, {"heat_capacity", "conductivity", "source", "iterations", "relaxation",
                              "field_tag", "gradient_tag", "reconstruction"}, "flow.thermal");
    thermal.solver.heat_capacity = checked_real<ComputeReal>(
        reader.number(table, "heat_capacity"), "flow.thermal.heat_capacity", reader);
    thermal.conductivity = checked_real<ComputeReal>(reader.number(table, "conductivity"),
                                                    "flow.thermal.conductivity", reader);
    thermal.source = checked_real<ComputeReal>(reader.number(table, "source", thermal.source), "flow.thermal.source", reader);
    if (!(thermal.solver.heat_capacity > 0 && thermal.conductivity > 0))
        reader.error("flow.thermal heat_capacity and conductivity must be positive");
    if (config.initial.snapshot.empty()) {
        config.initial.temperature = checked_real<StorageReal>(
            reader.number(initial, "temperature", config.initial.temperature), "flow.initial.temperature", reader);
        if (!(config.initial.temperature > 0)) reader.error("flow.initial.temperature must be positive");
    }

    read_reconstruction(equation.reconstruction, reader.table(table, "reconstruction"), reader,
                        "flow.thermal.reconstruction");
    equation.outer.iterations = reader.positive_integer(table, "iterations", equation.outer.iterations);
    equation.outer.relaxation = reader.number(table, "relaxation", equation.outer.relaxation);
    if (!(equation.outer.relaxation > 0 && equation.outer.relaxation <= 1))
        reader.error("flow.thermal.relaxation must be in (0, 1]");
    if (!equation.deferred() &&
        (equation.outer.iterations != 1 || equation.outer.relaxation != 1))
        reader.error("flow.thermal deferred updates require higher-order convection or nonorthogonal correction");
    read_linear(equation.linear, reader.table(linear, "temperature"), reader, "flow.linear_solver.temperature");

    equation.field_tag = reader.integer(table, "field_tag", equation.field_tag);
    equation.gradient_tag = reader.integer(table, "gradient_tag", equation.gradient_tag);
}

/// @brief Reads one SA update per flow iteration.
/// @param config Flow settings with the molecular viscosity and start mode already set.
/// @param flow Parent flow table.
/// @param reader Reports missing or inconsistent inputs.
void read_turbulence(Configuration& config, const toml::table& flow, const TomlReader& reader) {
    const auto& linear = reader.table(flow, "linear_solver");
    const auto& initial = reader.table(flow, "initial");
    if (!flow.contains("turbulence")) {
        if (initial.contains("nu_tilde") || linear.contains("nu_tilde"))
            reader.error("nu_tilde settings require [flow.turbulence]");
        return;
    }
    auto& sa = config.turbulence.emplace();
    auto& equation = sa.solver.scalar;
    inherit_flow_options(equation, config.solver);
    const auto& table = reader.table(flow, "turbulence");
    reader.check_keys(table, {"model", "wall_distance", "inlet", "backflow", "reconstruction", "relaxation",
                              "relative_tolerance", "absolute_tolerance", "field_tag", "gradient_tag"}, "flow.turbulence");
    if (reader.nonempty_string(table, "model") != "sa_neg")
        reader.error("flow.turbulence.model must be sa_neg");
    if (!(config.dynamic_viscosity > 0))
        reader.error("SA-neg requires positive flow.transport.dynamic_viscosity");
    using Method = mesh::host::WallDistanceMethod;
    sa.wall_distance = reader.choice(table, "wall_distance", sa.wall_distance,
                                             {{"geometric", Method::Geometric}, {"graph", Method::Graph}});
    if (config.initial.snapshot.empty())
        config.initial.nu_tilde = checked_real<StorageReal>(reader.number(initial, "nu_tilde"), "flow.initial.nu_tilde", reader);
    if (table.contains("inlet"))
        sa.inlet = checked_real<ComputeReal>(reader.number(table, "inlet"), "flow.turbulence.inlet", reader);
    if (table.contains("backflow"))
        sa.backflow = checked_real<ComputeReal>(reader.number(table, "backflow"), "flow.turbulence.backflow", reader);
    equation.outer.relaxation = reader.number(table, "relaxation", equation.outer.relaxation);
    if (!(equation.outer.relaxation > 0 && equation.outer.relaxation <= 1))
        reader.error("flow.turbulence.relaxation must be in (0, 1]");
    sa.solver.relative_tolerance = checked_real<AccumulationReal>(
        reader.number(table, "relative_tolerance", sa.solver.relative_tolerance), "flow.turbulence.relative_tolerance", reader);
    sa.solver.absolute_tolerance = checked_real<AccumulationReal>(
        reader.number(table, "absolute_tolerance", sa.solver.absolute_tolerance), "flow.turbulence.absolute_tolerance", reader);
    if (sa.solver.relative_tolerance < 0 || sa.solver.relative_tolerance >= 1 || sa.solver.absolute_tolerance < 0)
        reader.error("flow.turbulence needs relative_tolerance in [0, 1) and nonnegative absolute_tolerance");
    equation.field_tag = reader.integer(table, "field_tag", equation.field_tag);
    equation.gradient_tag = reader.integer(table, "gradient_tag", equation.gradient_tag);
    read_reconstruction(equation.reconstruction, reader.table(table, "reconstruction"), reader, "flow.turbulence.reconstruction");
    read_linear(equation.linear, reader.table(linear, "nu_tilde"), reader, "flow.linear_solver.nu_tilde");
}

/// @brief Decodes the flow configuration independently of the application.
/// @param root Root table of the TOML document.
/// @param reader Reads and validates the configuration.
/// @return Parsed SIMPLE configuration.
Configuration decode(const toml::table& root, const TomlReader& reader) {
    const auto& flow = reader.table(root, "flow", true);
    reader.check_keys(flow, {"physics", "initial", "numerics", "transport", "time", "simple", "linear_solver",
                             "compatibility", "mpi", "output", "thermal", "turbulence"}, "flow");

    Configuration config;
    auto& solver = config.solver;
    const auto& physics = reader.table(flow, "physics");
    reader.check_keys(physics, {"density", "body_force"}, "flow.physics");
    solver.density = reader.number(physics, "density", solver.density);
    if (physics.contains("body_force"))
        config.body_force = read_vector<ComputeReal>(physics, "body_force", reader);
    if (!(solver.density > 0)) reader.error("flow.physics.density must be positive");

    const auto& initial = reader.table(flow, "initial");
    reader.check_keys(initial, {"pressure", "velocity", "temperature", "nu_tilde", "snapshot"}, "flow.initial");
    if (initial.contains("snapshot")) {
        if (initial.contains("pressure") || initial.contains("velocity") || initial.contains("temperature") ||
            initial.contains("nu_tilde"))
            reader.error("flow.initial.snapshot is mutually exclusive with uniform initial fields");
        config.initial.snapshot = reader.nonempty_string(initial, "snapshot");
    } else {
        config.initial.pressure = checked_real<StorageReal>(
            reader.number(initial, "pressure", config.initial.pressure), "flow.initial.pressure", reader);
        if (initial.contains("velocity"))
            config.initial.velocity = read_vector<StorageReal>(initial, "velocity", reader);
    }

    read_numerics(solver, reader.table(flow, "numerics"), reader);
    const auto& transport = reader.table(flow, "transport");
    reader.check_keys(transport, {"dynamic_viscosity", "bulk_viscosity", "transpose_viscous"}, "flow.transport");
    const auto viscosity = reader.number(transport, "dynamic_viscosity", config.dynamic_viscosity);
    solver.bulk_viscosity = reader.number(transport, "bulk_viscosity", solver.bulk_viscosity);
    solver.transpose_viscous = reader.boolean(transport, "transpose_viscous", solver.transpose_viscous);
    if (viscosity < 0 || solver.bulk_viscosity < 0)
        reader.error("flow.transport viscosities must be nonnegative");
    config.dynamic_viscosity = checked_real<ComputeReal>(viscosity, "flow.transport.dynamic_viscosity", reader);

    using Scheme = numerics::time::Scheme;
    const auto& time = reader.table(flow, "time");
    reader.check_keys(time, {"scheme", "dt", "steps", "transient_rhie_chow_lag"}, "flow.time");
    solver.time_scheme = reader.choice(time, "scheme", solver.time_scheme, {
        {"steady", Scheme::Steady}, {"backward_euler", Scheme::BackwardEuler}, {"bdf2", Scheme::Bdf2}});
    solver.time_step = reader.number(time, "dt", solver.time_step);
    config.steps = reader.positive_integer(time, "steps", config.steps);
    solver.transient_rhie_chow_lag = reader.boolean(time, "transient_rhie_chow_lag", solver.transient_rhie_chow_lag);
    if (!(solver.time_step > 0)) reader.error("flow.time.dt must be positive");
    if (solver.time_scheme == Scheme::Steady && (time.contains("dt") || time.contains("steps")))
        reader.error("flow.time steady scheme takes neither dt nor steps");

    read_simple(solver, reader.table(flow, "simple"), reader);
    const auto& linear = reader.table(flow, "linear_solver");
    reader.check_keys(linear, {"momentum", "pressure", "temperature", "nu_tilde"}, "flow.linear_solver");
    read_linear(solver.momentum_linear, reader.table(linear, "momentum"), reader, "flow.linear_solver.momentum");
    read_linear(solver.pressure_linear, reader.table(linear, "pressure"), reader, "flow.linear_solver.pressure");

    read_compatibility(solver.compatibility, reader.table(flow, "compatibility"), reader);
    read_thermal(config, flow, reader);
    read_turbulence(config, flow, reader);
    read_mpi(config, reader.table(flow, "mpi"), reader);

    const auto& output = reader.table(flow, "output");
    reader.check_keys(output, {"directory", "every", "gradients"}, "flow.output");
    if (output.contains("directory")) config.output.directory = reader.nonempty_string(output, "directory");
    config.output.gradients = reader.boolean(output, "gradients", config.output.gradients);
    config.output.every = reader.integer(output, "every", config.output.every);
    if (config.output.every < 0) reader.error("flow.output.every must be nonnegative");
    return config;
}

} // namespace

Configuration parse_config(std::string_view text) {
    return mpi::guarded([&] {
        const TomlReader reader{"SIMPLE configuration"};
        return decode(reader.parse_text(text), reader);
    });
}

Configuration read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return parse_config(toml_config::read_broadcast(file, comm));
}

} // namespace krona::transport::incompressible