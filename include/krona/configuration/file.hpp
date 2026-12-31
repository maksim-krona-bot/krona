#pragma once

#include <krona/configuration/document.hpp>
#include <krona/mpi/communicator.hpp>

namespace krona::configuration {

/// @brief Reads a file on one rank and parses the broadcast bytes on every rank.
/// @details Blocking collective. Supply the same communicator, root and file name on all ranks.
///          I/O and parse failures terminate the MPI job. Guard subsequent application decoding
///          with mpi::guarded() when a local validation error must also terminate the job.
/// @param file TOML input, opened only on root.
/// @param comm Live mesh or application communicator.
/// @param root Rank that reads the file.
/// @return An independent immutable document on each rank.
[[nodiscard]] Document read_file(const std::filesystem::path& file, mpi::CommView comm,
                                 std::int32_t root = 0) noexcept;

} // namespace krona::configuration
