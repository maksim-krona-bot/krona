#pragma once

#include <krona/mpi/communicator.hpp>

namespace krona::apps::compressible_solver {

/// @brief Selects a common CLI action and runs the compressible flow solver on all ranks.
[[nodiscard]] int run(int argc, char* const* argv, mpi::CommView comm) noexcept;

} // namespace krona::apps::compressible_solver
