#pragma once

#include <krona/mpi/communicator.hpp>
#include <krona/solvers/scalar/options.hpp>
#include <krona/transport/scalar/output_options.hpp>
#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace krona::transport::scalar {

/// @brief Optional uniform initial value or field snapshot for the application.
struct InitialOptions {
    std::optional<double> value;        ///< Uniform initial value when no snapshot is given.
    std::filesystem::path snapshot;     ///< HDF5 snapshot path; mutually exclusive with value.
};

/// @brief Prescribed uniform advection velocity and impermeable boundaries.
struct VelocityOptions {
    std::array<double, 3> value{};                 ///< Cartesian velocity components.
    std::vector<std::string> impermeable_patches;  ///< Names of patches with zero convective mass flux.
};

/// @brief Host settings for the scalar equation selected by [scalars.<field>].
struct Configuration {
    std::string field;                ///< Name of the scalar field being solved.
    InitialOptions initial;           ///< Uniform starting value or snapshot path.
    VelocityOptions velocity;         ///< Prescribed velocity and impermeable patch names.
    double density = 1;               ///< Uniform density used for cell masses and face mass fluxes.
    double diffusion = 0.01;          ///< Coefficient Gamma in the diffusive flux.
    double source = 0;                ///< Configured source per unit cell volume.
    solvers::scalar::Options solver;  ///< Discretization, time integration and solver controls.
    int steps = 1;                    ///< Number of requested transient steps.
    OutputOptions output;             ///< Snapshot destination and frequency.
};

/// @brief Parses only the selected scalar table from TOML text.
/// @param text Complete TOML input containing `[scalars.<field>]`.
/// @param field Name of the scalar table to decode.
/// @return Validated configuration for the selected scalar.
/// @details Other scalars and application tables in `text` are ignored.
[[nodiscard]] Configuration parse_config(std::string_view text, std::string_view field);

/// @brief Reads a TOML file on rank zero and parses the broadcast text on every rank.
/// @param file TOML file path read on rank zero of `comm`.
/// @param field Name of the scalar table to decode.
/// @param comm Communicator shared by all callers.
/// @return Validated configuration for the selected scalar on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm);

} // namespace krona::transport::scalar
