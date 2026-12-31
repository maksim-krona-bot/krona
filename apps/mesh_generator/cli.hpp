#pragma once

#include <cstdio>
#include <string>
#include <string_view>

namespace krona::apps::mesh_generator {

/// @brief Selects the amount of rank-zero diagnostic output.
enum class Verbosity : int {
    quiet,   ///< Warnings and final write confirmation only.
    summary, ///< Mesh metadata, entity counts, and total cells.
    detailed ///< Summary plus per-block subdivisions/grading and patch counts.
};

/// @brief Selects execution, successful help output, or a command-line error.
enum class CliAction : int {
    run,  ///< Proceed with mesh generation.
    help, ///< Print usage and exit with success.
    error ///< Print error diagnostic and exit with failure.
};

/// @brief Stores validated input/output paths and requested diagnostic verbosity.
struct Options {
    std::string input;                   ///< Input TOML configuration path.
    std::string output;                  ///< Output CGNS file path.
    Verbosity verbosity = Verbosity::quiet; ///< Rank-zero diagnostic level.
};

/// @brief Owns parsed options and static error diagnostics independently of `argv`.
struct ParseResult {
    Options options;               ///< Decoded CLI options (valid when `action == CliAction::run`).
    CliAction action = CliAction::run; ///< Action selected across all MPI ranks.
    std::string_view error;        ///< Static error summary (valid when `action == CliAction::error`).
    std::string_view argument;     ///< Offending token slice (valid when `action == CliAction::error`).
};

/// @brief Parses CLI syntax locally without MPI communication or file access.
/// @param argc Argument count from `main()`.
/// @param argv Argument vector from `main()`.
/// @return Parsed options or help/error action.
[[nodiscard]] ParseResult parse_arguments(int argc, char *const *argv);

/// @brief Prints command-line syntax and examples to `stream`.
/// @param stream Output stream (typically `stdout` or `stderr`).
void usage(std::FILE *stream) noexcept;

/// @brief Prints a length-bounded CLI error diagnostic followed by usage text.
/// @param result Error result returned by `parse_arguments()`.
/// @param stream Output stream (typically `stderr`).
void print_error(const ParseResult &result, std::FILE *stream) noexcept;

} // namespace krona::apps::mesh_generator
