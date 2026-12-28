#pragma once

#include <krona/mpi/communicator.hpp>

namespace krona::apps::incompressible_solver {

/// @brief Selects a common CLI action and runs the incompressible flow solver on all ranks.
/// @param argc Argument count including the program name.
/// @param argv Original command-line arguments.
/// @param comm Live communicator shared by all solver ranks.
/// @return Process exit status.
[[nodiscard]] int run(int argc, char* const* argv, mpi::CommView comm) noexcept;

} // namespace krona::apps::incompressible_solver
