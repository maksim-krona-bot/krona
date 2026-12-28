#pragma once

#include <krona/mpi/communicator.hpp>

#include <cstdio>
#include <string>

namespace krona::apps::solver_cli {

/// @brief Controls the amount of solver progress reported to the user.
enum class Verbosity : int { quiet, summary, detailed };

/// @brief Command-line arguments distributed from rank zero.
struct Options {
    std::string mesh;                       ///< Decomposed solver mesh.
    std::string config;                     ///< Transport or flow configuration.
    std::string boundary;                   ///< Boundary configuration.
    std::string output_directory;           ///< Optional override for the snapshot directory.
    std::string field = "phi";              ///< Selected scalar when the application accepts --field.
    Verbosity verbosity = Verbosity::quiet; ///< Requested diagnostic detail.
};

/// @brief Application-specific help and supported options.
struct Program {
    const char* name;                    ///< Prefix for command-line errors.
    void (*usage)(std::FILE*) noexcept;  ///< Prints this application's help.
    bool allow_field = false;            ///< Whether to accept --field.
};

using Solve = int (*)(const Options&, mpi::CommView); ///< Collective solver entry point.

/// @brief Parses arguments on rank zero and starts the backend only for a valid solve request.
/// @param argc Argument count including the program name.
/// @param argv Command-line arguments.
/// @param comm Live communicator shared by the solver ranks.
/// @param app Help text and options supported by this application.
/// @param solve Collective driver called while the linear algebra runtime is alive.
/// @return Process status shared by the participating ranks.
[[nodiscard]] int run(int argc, char* const* argv, mpi::CommView comm, const Program& app, Solve solve) noexcept;

} // namespace krona::apps::solver_cli
