#pragma once

#include <krona/mpi/communicator.hpp>
#include <krona/solvers/compressible/options.hpp>
#include <krona/transport/properties/options.hpp>
#include <array>
#include <filesystem>
#include <string_view>

namespace krona::transport::compressible {

/// @brief Initial primitive state or field snapshot used by the application.
struct InitialOptions {
    double pressure = 0;
    double temperature = 0;
    std::array<double, 3> velocity{};
    std::filesystem::path snapshot;
};

/// @brief Host settings selected by [flow] in the solver TOML.
struct Configuration {
    double gamma = 1.4;
    double gas_constant = 287.05;
    InitialOptions initial;
    solvers::compressible::Options solver;                                 ///< Discretization, time integration and solver controls.
    properties::MolecularOptions molecular;                                ///< Molecular transport correlations.
    int steps = 1;                                                         ///< Number of physical steps to take in this run.
    std::filesystem::path output_directory;
    bool output_gradients = false;                                         ///< Include primitive gradients in snapshots.
    int output_every = 0;                                                  ///< Interval between transient snapshots; zero writes only the final state.
};

/// @brief Parses the [flow] table and validates the settings locally.
/// @param text Whole TOML input containing [flow.initial].
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads on rank zero, broadcasts the text and parses on every rank.
/// @param file TOML file read by rank zero of comm.
/// @param comm Communicator shared by all callers.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::transport::compressible
