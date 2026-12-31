#pragma once

#include <krona/boundary/configuration.hpp>
#include <krona/boundary/physical/configuration.hpp>
#include <krona/mpi/communicator.hpp>

#include <filesystem>
#include <string_view>

namespace krona::boundary::physical {

/// @brief Decodes physical conditions from an already parsed patch list.
/// @param input Shared boundary settings.
/// @return Typed conditions independent of the input document.
[[nodiscard]] Configuration decode_config(const boundary::Configuration& input);

/// @brief Parses the physical boundary configuration on the calling rank.
/// @param text TOML text containing patch definitions.
/// @return Parsed Configuration.
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads TOML on rank 0, broadcasts the text and parses on every rank.
/// @param file Path opened by rank 0 of comm.
/// @param comm Communicator whose ranks all participate in the read.
/// @return Parsed Configuration on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::boundary::physical
