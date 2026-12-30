#include <harness/runner.hpp>
#include <krona/transport/incompressible/config.hpp>
#include <krona/transport/turbulence/wall_units.hpp>

#include <array>

namespace sa_setup_tests {
using namespace krona;
using test::Exec;
using test::check;
using R = ComputeReal;
using transport::incompressible::parse_config;

/// @brief Checks both shear directions, the transpose term and zero shear.
/// @param exec Test execution instance.
void wall_units(const Exec& exec) {
    (void)exec;
    using transport::turbulence::wall_units;
    const math::Vector3<GeometryReal> bottom{0, -1, 0};
    // du/dy + dv/dx = 4. The normal strain must drop out of the wall shear.
    const numerics::viscous::VelocityGradient<R> gradient{0, 3, 0, 1, 7, 0, 0, 0, 0};
    const auto result = wall_units(gradient, bottom, R{0.25}, R{2}, R{0.5});
    check(result.valid && result.shear.x == 2 && result.shear.y == 0 && result.shear.z == 0, "fluid on wall");
    check(result.friction_velocity == 1 && result.y_plus == 1, "wall scales");
    const auto top = wall_units(gradient, math::Vector3<GeometryReal>{0, 1, 0}, R{1}, R{2}, R{0.5});
    check(top.shear.x == -2 && top.friction_velocity == 1 && top.y_plus == 4, "opposite wall");
    const auto rest = wall_units({}, bottom, R{1}, R{1}, R{1});
    check(rest.valid && rest.friction_velocity == 0 && rest.y_plus == 0, "zero shear");
    check(!wall_units(gradient, bottom, R{0}, R{1}, R{1}).valid, "zero height");
    check(!wall_units(gradient, bottom, R{1}, R{1}, R{0}).valid, "zero viscosity");
}

/// @brief Checks signed initial and incoming data, linear options and restart defaults.
void configuration(const Exec&) {
    check(!parse_config("[flow]").turbulence, "laminar by default");
    const auto cfg = parse_config(R"(
[flow.initial]
nu_tilde = -0.25
[flow.turbulence]
model = "sa_neg"
wall_distance = "graph"
inlet = 0.125
backflow = -0.5
relaxation = 0.75
absolute_tolerance = 0.25
relative_tolerance = 0.0625
field_tag = 211
gradient_tag = 212
[flow.turbulence.reconstruction]
method = "linear"
[flow.linear_solver.nu_tilde]
maximum_iterations = 37
)");
    const auto& sa = cfg.turbulence.value();
    check(cfg.initial.nu_tilde == -0.25 && sa.inlet == 0.125 && sa.backflow == -0.5, "signed data");
    check(sa.wall_distance == mesh::host::WallDistanceMethod::Graph, "graph distance");
    const auto& equation = sa.solver.scalar;
    check(equation.outer.relaxation == 0.75 && equation.linear.maximum_iterations == 37, "solver settings");
    check(sa.solver.absolute_tolerance == 0.25 && sa.solver.relative_tolerance == 0.0625, "stopping criteria");
    check(equation.field_tag == 211 && equation.gradient_tag == 212, "MPI tags");
    check(equation.reconstruction.method == numerics::reconstruction::Method::Linear, "linear reconstruction");
    const auto restart = parse_config("[flow.initial]\nsnapshot='saved.h5'\n[flow.turbulence]\nmodel='sa_neg'");
    check(restart.turbulence->wall_distance == mesh::host::WallDistanceMethod::Geometric, "geometric default");
    check(restart.initial.snapshot == "saved.h5", "restart");
}

/// @brief Rejects an unknown closure.
void reject_model(const Exec&) { (void)parse_config("[flow.turbulence]\nmodel='unknown'"); }

/// @brief Rejects inviscid SA runs.
void reject_viscosity(const Exec&) {
    (void)parse_config("[flow.transport]\ndynamic_viscosity=0\n[flow.turbulence]\nmodel='sa_neg'");
}

/// @brief Rejects a uniform starting value alongside a restart file.
void reject_restart(const Exec&) {
    (void)parse_config("[flow.initial]\nnu_tilde=0\nsnapshot='saved.h5'\n[flow.turbulence]\nmodel='sa_neg'");
}

/// @brief Rejects collisions between thermal and SA halo tags.
void reject_tags(const Exec&) {
    (void)parse_config("[flow.thermal]\nheat_capacity=1\nconductivity=1\n[flow.initial]\nnu_tilde=0\n"
                       "[flow.turbulence]\nmodel='sa_neg'\nfield_tag=102");
}

/// @brief Rejects unused SA settings.
void reject_disabled(const Exec&) { (void)parse_config("[flow.initial]\nnu_tilde=0"); }
} // namespace sa_setup_tests

/// @brief Runs one setup test.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using namespace sa_setup_tests;
    using test::Case;
    const std::array cases{Case{"wall_units", wall_units}, Case{"configuration", configuration},
                           Case{"reject_model", reject_model}, Case{"reject_viscosity", reject_viscosity},
                           Case{"reject_restart", reject_restart}, Case{"reject_tags", reject_tags},
                           Case{"reject_disabled", reject_disabled}};
    return test::run(argc, argv, "transport.turbulence.setup", cases);
}
