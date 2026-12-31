#pragma once

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/topology.hpp>
#include <krona/mpi/communicator.hpp>

#include <string>

namespace krona::mesh::generation {

/// @brief Writes `HEXA_8` volume cells and outward `QUAD_4` boundary sections collectively to CGNS.
/// @param filepath Destination CGNS file path (replaced if it already exists).
/// @param config Unchanged configuration matching `topo`.
/// @param topo Built macro-block topology matching `config`.
/// @param comm Live MPI communicator; every rank must participate with the same path and inputs.
/// @details Blocking and collective. Uses bounded per-rank host buffers (`KRONA_MESH_WRITE_BUFFER_BYTES`,
/// default 64 MiB) so peak memory does not scale with total mesh size.
void write(const std::string &filepath, const GeneratorConfig &config,
           const MacroTopology &topo, mpi::CommView comm) noexcept;

} // namespace krona::mesh::generation
