#pragma once

#include <krona/mpi/communicator.hpp>
#include <krona/solvers/incompressible/options.hpp>
#include <krona/solvers/incompressible/thermal_options.hpp>
#include <krona/solvers/turbulence/options.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/transport/scalar/output_options.hpp>
#include <array>
#include <filesystem>
#include <optional>
#include <string_view>

namespace krona::transport::incompressible {

/// @brief Uniform initial fields or a field snapshot for the application.
struct InitialOptions {
    StorageReal pressure = 0;                                              ///< Uniform starting pressure, which may be gauge pressure.
    std::array<StorageReal, 3> velocity{};                                 ///< Uniform starting Cartesian velocity.
    StorageReal temperature = 300;                                         ///< Uniform absolute temperature in thermal runs.
    StorageReal nu_tilde = 0;                                              ///< Signed SA working variable in m^2/s.
    std::filesystem::path snapshot;                                        ///< HDF5 field snapshot path, mutually exclusive with uniform fields.
};

/// @brief Constant-property energy equation driven by the corrected SIMPLE mass flux.
struct ThermalConfiguration {
    solvers::incompressible::ThermalOptions solver;                        ///< Heat capacity and temperature solve.
    ComputeReal conductivity = 1;                                          ///< Thermal conductivity in W/(m K).
    ComputeReal source = 0;                                                ///< Volumetric heat addition in W/m^3.
};

/// @brief Controls for the SA-neg equation and its incoming fluid.
struct TurbulenceConfiguration {
    mesh::host::WallDistanceMethod wall_distance
            = mesh::host::WallDistanceMethod::Geometric;                   ///< Distance to no-slip walls.
    std::optional<ComputeReal> inlet;                                      ///< Working variable at velocity inlets.
    std::optional<ComputeReal> backflow;                                   ///< Working variable on incoming pressure outlet faces.
    solvers::turbulence::Options solver;                                   ///< Scalar solve and nonlinear stopping criteria.
};

/// @brief Host configuration of a constant-density flow from the `[flow]` table.
/// @details The application owns the initial fields, physical data providers and output schedule.
struct Configuration {
    std::optional<TurbulenceConfiguration> turbulence;                     ///< Present for SA-neg runs.
    std::optional<ThermalConfiguration> thermal;                           ///< Present when [flow.thermal] is configured.
    InitialOptions initial;                                                ///< Uniform initial fields or an HDF5 snapshot.
    ComputeReal dynamic_viscosity = static_cast<ComputeReal>(1e-3);        ///< Uniform dynamic viscosity.
    std::array<ComputeReal, 3> body_force{};                               ///< Uniform force per unit volume.
    int steps = 1;                                                         ///< Number of physical steps for a transient run.
    scalar::OutputOptions output;                                          ///< Snapshot directory and interval.

    solvers::incompressible::Options solver;                               ///< SIMPLE controls, material constants and discretization.
};

/// @brief Parses and validates the [flow] table locally.
/// @param text Complete TOML input containing [flow].
/// @return SIMPLE configuration selected by [flow].
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads the TOML file on rank zero and parses the broadcast text on every rank.
/// @param file TOML file path read by rank zero of comm.
/// @param comm Communicator shared by all callers.
/// @return SIMPLE configuration selected by [flow] on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::transport::incompressible
