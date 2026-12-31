#include <harness/host_runner.hpp>
#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/physical/models.hpp>
#include <krona/boundary/scalar/config.hpp>
#include <krona/boundary/validate_combination.hpp>

#include <array>
#include <filesystem>
#include <string_view>

namespace {
using namespace krona;
namespace ph = boundary::physical;
namespace sc = boundary::scalar;
using test::host::check;
using Liquid = thermodynamics::ConstantDensity<ComputeReal>;

/// @brief Checks that the selected decoder reports the bad key.
/// @tparam Read Operation that must reject the input.
/// @param read Decoder call.
/// @param path Expected path to the input error.
template<class Read>
void rejected(Read read, std::string_view path) {
    try {
        read();
    } catch (const configuration::Error& error) {
        check(error.path == path, error.what());
        return;
    }
    check(false, "Invalid input accepted");
}

/// @brief Decodes three independent fields without opening CSV files or checking other models.
void shared_input(mpi::CommView) {
    const boundary::Configuration input{configuration::Document::parse(R"(
[[boundary]]
patch_id = 0
name = "in"
[boundary.physical]
type = "VELOCITY_INLET"
velocity = [0, "uy.csv", -0.5]
temperature = 350
[boundary.scalar.temperature]
type = "FIXED_VALUE"
value = 280
[boundary.scalar."dye.red"]
type = "FIXED_FLUX"
flux = "dye.csv"
[boundary.scalar.unused]
type = 42
[boundary.turbulence]
inlet = false
[unlabelled.scalar."dye.red"]
type = "ZERO_GRADIENT"
)")};
    const auto flow = ph::decode_config(input);
    const auto dye = sc::decode_config(input, "dye.red");
    const auto temperature = sc::decode_config(input, "temperature");
    const auto& inlet = std::get<ph::VelocityInlet<ph::InputParameter>>(flow.patches.at(0).condition);
    check(std::get<std::filesystem::path>(inlet.velocity[1]) == "uy.csv", "Velocity component path");
    check(std::get<double>(inlet.velocity[2]) == -0.5, "Velocity component constant");
    check(std::get<double>(inlet.temperature) == 350, "Physical temperature");
    check(std::get<double>(temperature.patches.at(0).condition.parameter) == 280, "Scalar temperature");
    check(std::get<std::filesystem::path>(dye.patches.at(0).condition.parameter) == "dye.csv", "Flux path");
    check(dye.unlabelled && !flow.unlabelled && !temperature.unlabelled, "Only dye has unlabelled data");
    boundary::validate_combination<ph::Incompressible<Liquid, true>>(flow, dye);
    boundary::validate_combination<ph::Incompressible<Liquid, false>>(flow, temperature);
    rejected([&] { (void)sc::decode_config(input, "unused"); }, "boundary[0].scalar.unused.type");
}

/// @brief Checks exact type and key spellings and the path of a nested error.
void invalid_input(mpi::CommView) {
    rejected([] { (void)ph::parse_config("[unlabelled.physical]\ntype='INLET_TOTAL_TP'"); },
             "unlabelled.physical.type");
    rejected([] { (void)ph::parse_config("[unlabelled.physical]\ntype='ISOTHERMAL_WALL'\nT_wall=320"); },
             "unlabelled.physical.temperature");
    rejected([] { (void)ph::parse_config(R"(
[unlabelled.physical]
type = "PRESSURE_OUTLET"
pressure = 0
[unlabelled.physical.backflow]
type = "DIRECTION_TEMPERATURE"
direction = [0, false, 1]
)"); }, "unlabelled.physical.backflow.direction[1]");
    rejected([] { (void)sc::parse_config("boundary_condition = []", "dye"); }, "");
    rejected([] { (void)ph::parse_config(R"(
[unlabelled.physical]
type = "FAR_FIELD"
pressure = 90000
temperature = 300
velocity = [1, 0, 0]
mach = 1.5
direction = [1, 0, 0]
)"); }, "unlabelled.physical");
}
} // namespace

/// @brief Runs the tests that use both decoders.
/// @param argc,argv Arguments from CTest.
/// @return Test runner status.
int main(int argc, char** argv) {
    using krona::test::host::Case;
    const std::array cases{Case{"shared_input", shared_input}, Case{"invalid_conditions", invalid_input}};
    return krona::test::host::run(argc, argv, "boundary.configuration", cases);
}
