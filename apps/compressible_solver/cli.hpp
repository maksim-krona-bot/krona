#pragma once

#include "../solver_cli.hpp"

namespace krona::apps::compressible_solver {

using solver_cli::Options;
using solver_cli::Verbosity;

inline constexpr char program[] = "krona_compressible_solver"; ///< Executable name in diagnostics.

/// @brief Prints command-line help without reading input files.
/// @param stream Destination for help or diagnostics.
void usage(std::FILE* stream) noexcept;

inline constexpr solver_cli::Program cli{program, usage}; ///< Supported command-line options.

} // namespace krona::apps::compressible_solver
