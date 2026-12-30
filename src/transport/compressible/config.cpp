#include <krona/transport/compressible/config.hpp>
#include <krona/config.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/toml_config/toml.hpp>

namespace krona::transport::compressible {
namespace {

using Quadrature = numerics::face_quadrature::Scheme;
using numerics::reconstruction::CellLimiter;
using numerics::reconstruction::RatioLimiter;
using toml_config::TomlReader;

void check_tolerances(const TomlReader& reader, double absolute, double relative, std::string_view table) {
    if (absolute < 0 || relative < 0 || relative >= 1 || (absolute == 0 && relative == 0))
        reader.error(std::string{table} + " tolerances require absolute >= 0, relative in [0, 1), and a positive tolerance");
}

/// @brief Reads transport correlations and the bulk viscosity used by the stress operator.
/// @param config Application and solver settings to populate.
/// @param table Molecular transport table.
/// @param reader Reads and validates the coefficients.
void read_molecular(Configuration& config, const toml::table& table, const TomlReader& reader) {
    reader.check_keys(table, {"enabled", "viscosity", "conductivity", "dynamic_viscosity", "bulk_viscosity",
        "thermal_conductivity", "prandtl", "reference_viscosity", "reference_temperature",
        "sutherland_temperature"}, "flow.transport");
    auto& result = config.molecular;
    result.viscosity = reader.choice(table, "viscosity", result.viscosity,
        {{"constant", properties::ViscosityModel::Constant}, {"sutherland", properties::ViscosityModel::Sutherland}});
    result.conductivity = reader.choice(table, "conductivity", result.conductivity,
        {{"constant", properties::ConductivityModel::Constant}, {"constant_prandtl", properties::ConductivityModel::ConstantPrandtl}});
    result.dynamic_viscosity = reader.number(table, "dynamic_viscosity", result.dynamic_viscosity);
    config.solver.bulk_viscosity = reader.number(table, "bulk_viscosity", config.solver.bulk_viscosity);
    result.thermal_conductivity = reader.number(table, "thermal_conductivity", result.thermal_conductivity);
    result.prandtl = reader.number(table, "prandtl", result.prandtl);
    result.reference_viscosity = reader.number(table, "reference_viscosity", result.reference_viscosity);
    result.reference_temperature = reader.number(table, "reference_temperature", result.reference_temperature);
    result.sutherland_temperature = reader.number(table, "sutherland_temperature", result.sutherland_temperature);
    if (result.dynamic_viscosity < 0 || config.solver.bulk_viscosity < 0 || result.thermal_conductivity < 0 ||
        result.prandtl <= 0 || result.reference_viscosity <= 0 || result.reference_temperature <= 0 ||
        result.sutherland_temperature < 0)
        reader.error("flow.transport has an invalid molecular coefficient or reference state");
}

/// @brief Reads the cell gradient method and its numerical controls.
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

/// @brief Reads the Riemann flux and its integration rule for the inviscid residual.
void read_convection(solvers::compressible::Options& solver, const toml::table& table, const TomlReader& reader) {
    reader.check_keys(table, {"flux", "quadrature"}, "flow.numerics.convection");
    using Flux = numerics::riemann::Method;
    solver.flux = reader.choice(table, "flux", solver.flux,
        {{"hllc", Flux::Hllc}, {"hll", Flux::Hll}, {"rusanov", Flux::Rusanov}, {"roe", Flux::Roe}});
    solver.quadrature = reader.choice(table, "quadrature", solver.quadrature,
        {{"centroid", Quadrature::Centroid}, {"gauss", Quadrature::Gauss}});
}

/// @brief Reads the face reconstruction and checks options specific to each method.
void read_reconstruction(numerics::reconstruction::Options& options, const toml::table& table, const TomlReader& reader) {
    reader.check_keys(table, {"method", "cell_limiter", "kappa", "tvd_limiter", "skew_correction"},
                      "flow.numerics.reconstruction");
    using Method = numerics::reconstruction::Method;
    options.method = reader.choice(table, "method", options.method,
        {{"first_order", Method::FirstOrder}, {"linear", Method::Linear},
         {"muscl_kappa", Method::MusclKappa}, {"tvd", Method::Tvd}, {"quadratic", Method::Quadratic}});
    options.cell_limiter = reader.choice(table, "cell_limiter", options.cell_limiter,
        {{"none", CellLimiter::None}, {"barth_jespersen", CellLimiter::BarthJespersen}});
    options.tvd_limiter = reader.choice(table, "tvd_limiter", options.tvd_limiter,
        {{"minmod", RatioLimiter::Minmod}, {"superbee", RatioLimiter::Superbee},
         {"monotonized_central", RatioLimiter::MonotonizedCentral}, {"van_leer", RatioLimiter::VanLeer},
         {"van_albada", RatioLimiter::VanAlbada}, {"koren", RatioLimiter::Koren}});
    options.kappa = reader.number(table, "kappa", options.kappa);
    options.skew_correction = reader.boolean(table, "skew_correction", options.skew_correction);

    if (options.kappa < -1 || options.kappa > 1)
        reader.error("flow.numerics.reconstruction.kappa must be in [-1, 1]");
    if (table.contains("kappa") && options.method != Method::MusclKappa)
        reader.error("flow.numerics.reconstruction.kappa requires muscl_kappa");
    if (table.contains("tvd_limiter") && options.method != Method::Tvd)
        reader.error("flow.numerics.reconstruction.tvd_limiter requires tvd");
    if (table.contains("skew_correction") && options.method != Method::MusclKappa && options.method != Method::Tvd)
        reader.error("flow.numerics.reconstruction.skew_correction requires muscl_kappa or tvd");
    if (options.cell_limiter != CellLimiter::None && !options.reconstructs())
        reader.error("flow.numerics.reconstruction.cell_limiter requires a high-order reconstruction");
}

/// @brief Decodes the common flow configuration independently of the executable.
Configuration decode(const toml::table& root, const TomlReader& reader) {
    const std::string section = "flow";
    const auto& flow = reader.table(root, section, true);
    reader.check_keys(flow, {"physics", "initial", "numerics", "time", "pseudo_time", "linear_solver",
                                        "output", "transport"}, section);

    Configuration config;
    auto& solver = config.solver;
    const auto& transport = reader.table(flow, "transport");
    solver.viscous_enabled = reader.boolean(transport, "enabled", solver.viscous_enabled);
    read_molecular(config, transport, reader);

    const auto& physics = reader.table(flow, "physics");
    reader.check_keys(physics, {"gamma", "gas_constant"}, section + ".physics");
    config.gamma = reader.number(physics, "gamma", config.gamma);
    config.gas_constant = reader.number(physics, "gas_constant", config.gas_constant);
    if (!(config.gamma > 1) || !(config.gas_constant > 0))
        reader.error(section + ".physics requires gamma > 1 and gas_constant > 0");

    const auto& initial = reader.table(flow, "initial", true);
    reader.check_keys(initial, {"pressure", "temperature", "velocity", "snapshot"}, section + ".initial");
    if (initial.contains("snapshot")) {
        if (initial.contains("pressure") || initial.contains("temperature") || initial.contains("velocity"))
            reader.error(section + ".initial snapshot is mutually exclusive with pressure, temperature and velocity");
        config.initial.snapshot = reader.nonempty_string(initial, "snapshot");
    } else {
        config.initial.pressure = reader.number(initial, "pressure");
        config.initial.temperature = reader.number(initial, "temperature");
        config.initial.velocity = reader.vector(initial, "velocity", config.initial.velocity);
        if (!(config.initial.pressure > 0) || !(config.initial.temperature > 0))
            reader.error(section + ".initial pressure and temperature must be positive");
    }

    const auto& numerics = reader.table(flow, "numerics");
    reader.check_keys(numerics, {"convection", "reconstruction", "gradient"}, "flow.numerics");
    read_convection(solver, reader.table(numerics, "convection"), reader);
    read_reconstruction(solver.reconstruction, reader.table(numerics, "reconstruction"), reader);
    read_gradient(solver.gradient, reader.table(numerics, "gradient"), reader);

    using Scheme = numerics::time::Scheme;
    const auto& time = reader.table(flow, "time");
    reader.check_keys(time, {"scheme", "dt", "steps"}, section + ".time");
    const auto scheme = reader.choice(time, "scheme", solver.time ? solver.time->scheme : Scheme::Steady, {
        {"steady", Scheme::Steady}, {"backward_euler", Scheme::BackwardEuler}, {"bdf2", Scheme::Bdf2}});
    if (scheme == Scheme::Steady) {
        if (time.contains("dt") || time.contains("steps"))
            reader.error("steady time scheme takes neither dt nor steps");
        solver.time.reset();
    } else {
        auto& physical = solver.time.emplace();
        physical.scheme = scheme;
        physical.dt = reader.number(time, "dt", physical.dt);
        if (!(physical.dt > 0)) reader.error(section + ".time.dt must be positive");
        config.steps = reader.positive_integer(time, "steps", config.steps);
    }

    const auto& pseudo = reader.table(flow, "pseudo_time");
    reader.check_keys(pseudo, {"cfl", "relaxation", "absolute_tolerance", "relative_tolerance",
                                          "iterations", "maximum_iterations"}, section + ".pseudo_time");
    auto& step = solver.pseudo_time;
    step.cfl = reader.number(pseudo, "cfl", step.cfl);
    step.relaxation = reader.number(pseudo, "relaxation", step.relaxation);
    step.absolute_tolerance = reader.number(pseudo, "absolute_tolerance", step.absolute_tolerance);
    step.relative_tolerance = reader.number(pseudo, "relative_tolerance", step.relative_tolerance);
    if (pseudo.contains("iterations") && pseudo.contains("maximum_iterations"))
        reader.error(section + ".pseudo_time takes either iterations or maximum_iterations");
    const char* iterations_key = pseudo.contains("maximum_iterations") ? "maximum_iterations" : "iterations";
    step.maximum_iterations = reader.positive_integer(pseudo, iterations_key, step.maximum_iterations);
    if (!(step.cfl > 0) || !(step.relaxation > 0 && step.relaxation <= 1))
        reader.error(section + ".pseudo_time requires cfl > 0 and relaxation in (0, 1]");
    check_tolerances(reader, step.absolute_tolerance, step.relative_tolerance, section + ".pseudo_time");

    const auto& linear = reader.table(flow, "linear_solver");
    reader.check_keys(linear, {"method", "preconditioner", "absolute_tolerance", "relative_tolerance",
                               "maximum_iterations", "restart_length", "verify_residual", "trilinos"},
                      section + ".linear_solver");
    auto& solve = solver.linear;
    solve.method = reader.nonempty_string(linear, "method", solve.method);
    solve.preconditioner = reader.nonempty_string(linear, "preconditioner", solve.preconditioner);
    solve.absolute_tolerance = reader.number(linear, "absolute_tolerance", solve.absolute_tolerance);
    if (linear.contains("relative_tolerance"))
        solve.relative_tolerance = reader.number(linear, "relative_tolerance");
    solve.maximum_iterations = reader.positive_integer(linear, "maximum_iterations", solve.maximum_iterations);
    solve.restart_length = reader.positive_integer(linear, "restart_length", solve.restart_length);
    solve.verify_residual = reader.boolean(linear, "verify_residual", solve.verify_residual);
    check_tolerances(reader, solve.absolute_tolerance, solve.effective_relative_tolerance<SolverReal>(), section + ".linear_solver");

    if (linear.contains("trilinos")) {
        const auto trilinos_section = section + ".linear_solver.trilinos";
        const auto& tr = reader.table(linear, "trilinos");
        reader.check_keys(tr, {"orthogonalization", "relaxation_type", "relaxation_sweeps",
                               "relaxation_damping", "rbiluk_level_of_fill", "preconditioner_update_every"},
                          trilinos_section);
        auto& opts = solve.trilinos;
        if (tr.contains("orthogonalization"))
            opts.orthogonalization = reader.nonempty_string(tr, "orthogonalization");
        if (tr.contains("relaxation_type"))
            opts.relaxation_type = reader.nonempty_string(tr, "relaxation_type");
        if (tr.contains("relaxation_sweeps"))
            opts.relaxation_sweeps = reader.positive_integer(tr, "relaxation_sweeps", 1);
        if (tr.contains("relaxation_damping")) {
            const double damping = reader.number(tr, "relaxation_damping", 1.0);
            if (!(damping > 0)) reader.error(trilinos_section + ".relaxation_damping must be positive");
            opts.relaxation_damping = damping;
        }
        if (tr.contains("rbiluk_level_of_fill")) {
            const int fill = reader.integer(tr, "rbiluk_level_of_fill", 0);
            if (fill < 0) reader.error(trilinos_section + ".rbiluk_level_of_fill must be nonnegative");
            opts.rbiluk_level_of_fill = fill;
        }
        opts.preconditioner_update_every =
            reader.positive_integer(tr, "preconditioner_update_every", opts.preconditioner_update_every);
    }

    const auto& output = reader.table(flow, "output");
    reader.check_keys(output, {"directory", "every", "gradients"}, section + ".output");
    if (output.contains("directory")) config.output_directory = reader.nonempty_string(output, "directory");
    config.output_gradients = reader.boolean(output, "gradients", config.output_gradients);
    config.output_every = reader.integer(output, "every", config.output_every);
    if (config.output_every < 0) reader.error(section + ".output.every must be nonnegative");
    return config;
}

} // namespace

Configuration parse_config(std::string_view text) {
    return mpi::guarded([&] {
        const TomlReader reader{"flow"};
        return decode(reader.parse_text(text), reader);
    });
}

Configuration read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return parse_config(toml_config::read_broadcast(file, comm));
}

} // namespace krona::transport::compressible