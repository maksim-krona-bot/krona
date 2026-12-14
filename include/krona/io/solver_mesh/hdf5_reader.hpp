#pragma once

#include <krona/mesh/host/mesh_part.hpp>
#include <krona/mpi/communicator.hpp>

#include <filesystem>

namespace krona::io::solver_mesh {

/// @brief Collectively loads consecutive blocks onto the ranks of each shared-memory group.
/// Returns a validated mesh with ghost donors and halo peers numbered in the supplied communicator.
/// Requires the saved MPI size and geometry precision; index widening is supported.
[[nodiscard]] mesh::host::MeshPart import_mesh_hdf5(const std::filesystem::path& path,
                                            mpi::CommView comm);

} // namespace krona::io::solver_mesh