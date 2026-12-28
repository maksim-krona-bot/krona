#pragma once

#include "../solver_cli.hpp"

namespace krona::apps::scalar_transport {

using solver_cli::Options;
using solver_cli::Verbosity;

/// @brief Prints command-line help without reading input files.
/// @param stream Destination for help or diagnostics.
void usage(std::FILE* stream) noexcept;

inline constexpr solver_cli::Program cli{"scalar_transport", usage, true}; ///< Supported command-line options.

} // namespace krona::apps::scalar_transport
