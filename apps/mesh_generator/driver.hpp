#pragma once

#include <krona/mpi/communicator.hpp>

namespace krona::apps::mesh_generator {

/// @brief Parses CLI arguments collectively and runs the mesh generator across all ranks.
/// @param argc Argument count from `main()`.
/// @param argv Argument vector from `main()`.
/// @param comm Live MPI communicator spanning all participating ranks.
/// @return `EXIT_SUCCESS` on completion or `--help`, `EXIT_FAILURE` on CLI error.
/// @details Blocking and collective. Configuration, topology, and CGNS failures terminate via `mpi::fatal()`.
[[nodiscard]] int run(int argc, char *const *argv, mpi::CommView comm) noexcept;

} // namespace krona::apps::mesh_generator
