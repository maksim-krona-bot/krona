#pragma once

#include <krona/mpi/collectives.hpp>

#include <filesystem>

namespace krona::apps {

/// @brief Prepares the directory shared by the ranks writing field snapshots.
inline void create_snapshot_directory(const std::filesystem::path& directory, mpi::CommView comm) {
    if (comm.rank() == 0) std::filesystem::create_directories(directory);
    mpi::barrier(comm);
}

} // namespace krona::apps
