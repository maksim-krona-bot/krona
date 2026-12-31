#include <krona/config.hpp>
#include <harness/host_runner.hpp>
#include <krona/configuration/file.hpp>

#include <array>

namespace {
using namespace krona;

/// @brief Verifies decoding on both ranks when the sender is rank one.
/// @param comm Two-rank test communicator.
void broadcast(mpi::CommView comm) {
    auto flow = configuration::read_file("input.toml", comm, 1).root().section("flow");
    auto options = flow.section("numerics").section("reconstruction");
    test::host::check(options.read<std::string>("method") == "muscl_kappa", "method");
    test::host::check(options.read<ComputeReal>("kappa") == 0.25, "kappa");
    options.require_all_read();
}

/// @brief Verifies that a root I/O error terminates the collective.
/// @param comm Two-rank test communicator.
void missing_file(mpi::CommView comm) {
    (void)configuration::read_file("missing-configuration-file.toml", comm, 1);
}

} // namespace

/// @brief Runs a collective configuration test.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using krona::test::host::Case;
    const std::array cases{Case{"broadcast", broadcast}, Case{"missing_file", missing_file}};
    return krona::test::host::run(argc, argv, "configuration", cases);
}
