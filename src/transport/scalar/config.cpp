#include <krona/transport/scalar/config.hpp>
#include <krona/config.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/toml_config/toml.hpp>

namespace krona::transport::scalar {
namespace {

using Quadrature = numerics::face_quadrature::Scheme;
using numerics::reconstruction::CellLimiter;
using numerics::reconstruction::RatioLimiter;

/// @brief Rejects an invalid tolerance pair before configuring the linear solver.
void validate_tolerances(const toml_config::TomlReader& reader, double relative, double absolute) {
    if (relative < 0 || relative >= 1 || absolute < 0 || (relative == 0 && absolute == 0))
        reader.error("tolerances require 0 <= relative < 1, absolute >= 0 and at least one nonzero value");
}

/// @brief Reads the spatial schemes and checks dependencies between them.
void read_numerics(solvers::scalar::Options& solver, const toml::table& n, const toml_config::TomlReader& reader) {
    reader.check_keys(n, {"gradient", "reconstruction", "convection", "diffusion"}, "numerics");

    const auto& convection = reader.table(n, "convection");
    reader.check_keys(convection, {"quadrature"}, "numerics.convection");
    solver.convection_quadrature = reader.choice(convection, "quadrature", solver.convection_quadrature, {
        {"centroid", Quadrature::Centroid}, {"gauss", Quadrature::Gauss}});
    if (!solver.convection && solver.convection_quadrature == Quadrature::Gauss)
        reader.error("Gauss quadrature requires enabled convection");

    const auto& g = reader.table(n, "gradient");
    reader.check_keys(g, {"method", "interpolation", "pivot_tolerance"}, "gradient");
    using GS = numerics::gradient::Scheme;
    using GI = numerics::gradient::Interpolation;
    solver.gradient.scheme = reader.choice(g, "method", solver.gradient.scheme, {
        {"green_gauss_cell", GS::GreenGaussCell}, {"green_gauss_face", GS::GreenGaussFace},
        {"least_squares_face", GS::LeastSquaresFace}});
    solver.gradient.interpolation = reader.choice(g, "interpolation", solver.gradient.interpolation, {
        {"arithmetic", GI::Arithmetic}, {"auxiliary_weights", GI::AuxiliaryWeights}});
    solver.gradient.pivot_tolerance = reader.number(g, "pivot_tolerance", solver.gradient.pivot_tolerance);
    if (!(solver.gradient.pivot_tolerance > 0 && solver.gradient.pivot_tolerance < 1))
        reader.error("gradient.pivot_tolerance must be in (0, 1)");

    const auto& r = reader.table(n, "reconstruction");
    reader.check_keys(r, {"method", "tvd_limiter", "kappa", "skew_correction", "cell_limiter", "regularization"},
                      "reconstruction");
    using numerics::reconstruction::Method;
    auto& options = solver.reconstruction;
    options.method = reader.choice(r, "method", options.method, {
        {"first_order", Method::FirstOrder}, {"linear", Method::Linear}, {"muscl_kappa", Method::MusclKappa},
        {"tvd", Method::Tvd}, {"quadratic", Method::Quadratic}});
    options.tvd_limiter = reader.choice(r, "tvd_limiter", options.tvd_limiter, {
        {"minmod", RatioLimiter::Minmod}, {"superbee", RatioLimiter::Superbee},
        {"monotonized_central", RatioLimiter::MonotonizedCentral},
        {"van_leer", RatioLimiter::VanLeer},
        {"van_albada", RatioLimiter::VanAlbada}, {"koren", RatioLimiter::Koren}});
    options.kappa = reader.number(r, "kappa", options.kappa);
    options.skew_correction = reader.boolean(r, "skew_correction", options.skew_correction);
    options.cell_limiter = reader.choice(r, "cell_limiter", options.cell_limiter, {
        {"none", CellLimiter::None}, {"barth_jespersen", CellLimiter::BarthJespersen},
        {"venkatakrishnan", CellLimiter::Venkatakrishnan}});
    options.regularization = reader.number(r, "regularization", options.regularization);
    if (options.kappa < -1 || options.kappa > 1) reader.error("reconstruction.kappa must be in [-1, 1]");
    if (options.regularization < 0) reader.error("reconstruction.regularization must be nonnegative");

    // Reject explicitly configured options that the selected reconstruction would ignore.
    if (r.contains("kappa") && options.method != Method::MusclKappa)
        reader.error("reconstruction.kappa requires muscl_kappa");
    if (r.contains("skew_correction") && options.method != Method::MusclKappa && options.method != Method::Tvd)
        reader.error("reconstruction.skew_correction requires muscl_kappa or tvd");
    if (r.contains("tvd_limiter") && options.method != Method::Tvd)
        reader.error("tvd_limiter requires tvd");
    if (r.contains("regularization") && options.cell_limiter != CellLimiter::Venkatakrishnan)
        reader.error("reconstruction.regularization requires venkatakrishnan");
    if (options.cell_limiter != CellLimiter::None && !options.reconstructs())
        reader.error("a cell limiter requires a high-order reconstruction");
    if (!solver.convection && options.reconstructs())
        reader.error("reconstruction requires enabled convection");

    const auto& d = reader.table(n, "diffusion");
    reader.check_keys(d, {"nonorthogonal_correction", "require_orthogonal", "orthogonality_tolerance"}, "diffusion");
    solver.nonorthogonal_correction = reader.boolean(d, "nonorthogonal_correction", solver.nonorthogonal_correction);
    // The uncorrected scheme requires orthogonal geometry by default.
    auto& geometry = solver.diffusion_geometry;
    geometry.require_orthogonal = reader.boolean(d, "require_orthogonal", !solver.nonorthogonal_correction);
    geometry.orthogonality_tolerance = reader.number(d, "orthogonality_tolerance", geometry.orthogonality_tolerance);
    if (geometry.orthogonality_tolerance < 0 || geometry.orthogonality_tolerance >= 1)
        reader.error("diffusion.orthogonality_tolerance must be in [0, 1)");
    if (solver.nonorthogonal_correction && !solver.diffusion)
        reader.error("diffusion correction requires enabled diffusion");
}

/// @brief Decodes one scalar table and validates the settings the application will consume.
Configuration decode(const toml::table& root, std::string_view field, const toml_config::TomlReader& reader) {
    if (field.empty()) reader.error("field name must not be empty");
    const auto& all = reader.table(root, "scalars", true);
    const auto& t = reader.table(all, field, true);
    reader.check_keys(t, {"physics", "initial", "numerics", "time", "linear_solver",
                                   "outer_iteration", "source", "output", "velocity"}, field);

    Configuration c;
    c.field = field;
    auto& solver = c.solver;
    const auto& p = reader.table(t, "physics");
    reader.check_keys(p, {"density", "diffusion_coefficient", "convection", "diffusion"}, "physics");
    c.density = reader.number(p, "density", c.density);
    c.diffusion = reader.number(p, "diffusion_coefficient", c.diffusion);
    solver.convection = reader.boolean(p, "convection", solver.convection);
    solver.diffusion = reader.boolean(p, "diffusion", solver.diffusion);
    if (!(c.density > 0) || c.diffusion < 0 || (solver.diffusion && !(c.diffusion > 0)))
        reader.error("density and enabled diffusion coefficient must be positive");

    const auto& initial = reader.table(t, "initial");
    reader.check_keys(initial, {"value", "snapshot"}, "initial");
    if (initial.contains("snapshot")) {
        if (initial.contains("value"))
            reader.error("initial.snapshot is mutually exclusive with initial.value");
        c.initial.snapshot = reader.nonempty_string(initial, "snapshot");
    } else if (initial.contains("value")) {
        c.initial.value = reader.number(initial, "value");
    }

    // Scheme checks use the just-read convection and diffusion switches.
    read_numerics(solver, reader.table(t, "numerics"), reader);

    using Scheme = numerics::time::Scheme;
    const auto& ti = reader.table(t, "time");
    reader.check_keys(ti, {"scheme", "dt", "steps"}, "time");
    solver.time_scheme = reader.choice(ti, "scheme", solver.time_scheme, {
        {"steady", Scheme::Steady}, {"backward_euler", Scheme::BackwardEuler}, {"bdf2", Scheme::Bdf2}});
    solver.time_step = reader.number(ti, "dt", solver.time_step);
    c.steps = reader.positive_integer(ti, "steps", c.steps);
    if (!(solver.time_step > 0)) reader.error("time.dt must be positive");
    if (solver.time_scheme == Scheme::Steady) {
        if (ti.contains("dt") || ti.contains("steps")) 
            reader.error("steady time scheme takes neither dt nor steps");
        if (!solver.convection && !solver.diffusion)
            reader.error("steady transport requires convection or diffusion");
    }

    const auto& o = reader.table(t, "outer_iteration");
    reader.check_keys(o, {"iterations", "relaxation"}, "outer_iteration");
    solver.outer.iterations = reader.positive_integer(o, "iterations", solver.outer.iterations);
    solver.outer.relaxation = reader.number(o, "relaxation", solver.outer.relaxation);
    if (!(solver.outer.relaxation > 0 && solver.outer.relaxation <= 1)) reader.error("relaxation must be in (0, 1]");

    auto& linear = solver.linear;
    const auto& table = reader.table(t, "linear_solver");
    reader.check_keys(table, {"method", "preconditioner", "relative_tolerance", "absolute_tolerance",
                          "maximum_iterations", "restart_length", "verify_residual", "trilinos"}, "linear_solver");
    linear.method = reader.nonempty_string(table, "method", linear.method);
    linear.preconditioner = reader.nonempty_string(table, "preconditioner", linear.preconditioner);
    if (table.contains("relative_tolerance"))
        linear.relative_tolerance = reader.number(table, "relative_tolerance");
    linear.absolute_tolerance = reader.number(table, "absolute_tolerance", linear.absolute_tolerance);
    linear.maximum_iterations = reader.positive_integer(table, "maximum_iterations", linear.maximum_iterations);
    linear.restart_length = reader.positive_integer(table, "restart_length", linear.restart_length);
    linear.verify_residual = reader.boolean(table, "verify_residual", linear.verify_residual);
    validate_tolerances(reader, linear.effective_relative_tolerance<SolverReal>(), linear.absolute_tolerance);

    if (table.contains("trilinos")) {
        const auto& tr = reader.table(table, "trilinos");
        reader.check_keys(tr, {"orthogonalization", "relaxation_type", "relaxation_sweeps",
                               "relaxation_damping", "rbiluk_level_of_fill", "preconditioner_update_every"},
                          "linear_solver.trilinos");
        auto& opts = linear.trilinos;
        if (tr.contains("orthogonalization"))
            opts.orthogonalization = reader.nonempty_string(tr, "orthogonalization");
        if (tr.contains("relaxation_type"))
            opts.relaxation_type = reader.nonempty_string(tr, "relaxation_type");
        if (tr.contains("relaxation_sweeps"))
            opts.relaxation_sweeps = reader.positive_integer(tr, "relaxation_sweeps", 1);
        if (tr.contains("relaxation_damping")) {
            const double damping = reader.number(tr, "relaxation_damping", 1.0);
            if (!(damping > 0)) reader.error("linear_solver.trilinos.relaxation_damping must be positive");
            opts.relaxation_damping = damping;
        }
        if (tr.contains("rbiluk_level_of_fill")) {
            const int fill = reader.integer(tr, "rbiluk_level_of_fill", 0);
            if (fill < 0) reader.error("linear_solver.trilinos.rbiluk_level_of_fill must be nonnegative");
            opts.rbiluk_level_of_fill = fill;
        }
        opts.preconditioner_update_every =
            reader.positive_integer(tr, "preconditioner_update_every", opts.preconditioner_update_every);
    }

    const auto& velocity = reader.table(t, "velocity");
    reader.check_keys(velocity, {"value", "impermeable_patches"}, "velocity");
    c.velocity.value = reader.vector(velocity, "value", c.velocity.value);
    for (const auto& entry : reader.array(velocity, "impermeable_patches", false)) {
        const auto name = entry.value<std::string>();
        if (!entry.is_string() || !name || name->empty())
            reader.error("velocity.impermeable_patches must contain nonempty strings");
        c.velocity.impermeable_patches.push_back(*name);
    }

    const auto& s = reader.table(t, "source");
    reader.check_keys(s, {"type", "value"}, "source");
    if (reader.nonempty_string(s, "type", "constant") != "constant") reader.error("source.type must be constant");
    c.source = reader.number(s, "value", c.source);

    const auto& output = reader.table(t, "output");
    reader.check_keys(output, {"directory", "every", "gradients"}, "output");
    if (output.contains("directory")) c.output.directory = reader.nonempty_string(output, "directory");
    c.output.gradients = reader.boolean(output, "gradients", c.output.gradients);
    c.output.every = reader.integer(output, "every", c.output.every);
    if (c.output.every < 0) reader.error("output.every must be nonnegative");
    return c;
}

} // namespace

Configuration parse_config(std::string_view text, std::string_view field) {
    return mpi::guarded([&] {
        const toml_config::TomlReader reader{"Scalar transport configuration"};
        return decode(reader.parse_text(text), field, reader);
    });
}

Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm) {
    return parse_config(toml_config::read_broadcast(file, comm), field);
}

} // namespace krona::transport::scalar