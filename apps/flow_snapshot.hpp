#pragma once

#include <krona/mpi/error.hpp>
#include <krona/io/solver_fields/hdf5.hpp>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>

namespace krona::apps {

/// @brief Computes the first step offset for a transient solve and checks the output index range.
/// @param initial Metadata of the supplied initial state, or zero for a uniform start.
/// @param steps Number of additional physical steps.
/// @return Last accepted physical index, ignoring steady iteration counts.
inline std::uint64_t restart_offset(io::solver_fields::Step initial, std::uint64_t steps) {
    const auto offset = initial.dt > 0 ? initial.step : std::uint64_t{0};
    mpi::require(steps <= std::numeric_limits<std::uint64_t>::max() - offset,
                 "Flow: physical snapshot index overflow");
    return offset;
}

/// @brief Selects a periodic or final snapshot for an accepted physical step.
/// @param directory Output directory, empty to disable output.
/// @param final_name Filename used when periodic output is disabled.
/// @param every Interval between numbered snapshots, zero for final output only.
/// @param accepted Absolute physical step including the restart offset.
/// @param final True for the final step of this run.
/// @return Destination path, or an empty path when no snapshot is due.
inline std::filesystem::path snapshot_path(const std::filesystem::path& directory,
                                           const std::string& final_name, std::uint64_t every,
                                           std::uint64_t accepted, bool final) {
    if (directory.empty() || (!final && (!every || accepted % every != 0))) return {};
    return directory / (every ? "step_" + std::to_string(accepted) + ".h5" : final_name);
}

} // namespace krona::apps
