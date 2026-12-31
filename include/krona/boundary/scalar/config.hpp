#pragma once

#include <krona/boundary/configuration.hpp>
#include <krona/boundary/scalar/configuration.hpp>
#include <krona/mpi/communicator.hpp>

#include <filesystem>
#include <string_view>

namespace krona::boundary::scalar {

/// @brief Decodes scalar conditions from an already parsed patch list.
/// @param input Shared boundary settings.
/// @param field Literal scalar field name.
/// @return Typed conditions independent of the input document.
[[nodiscard]] Configuration decode_config(const boundary::Configuration& input, std::string_view field);

/// @brief Parses one scalar field's conditions from TOML text on the calling rank.
/// @param text Contents of the configuration file.
/// @param field Name to select under each patch's scalar table.
/// @return Parsed Configuration for field.
[[nodiscard]] Configuration parse_config(std::string_view text, std::string_view field);

/// @brief Reads TOML on rank 0, broadcasts the text and parses one field on every rank.
/// @param file Path opened by rank 0 of comm.
/// @param field Name to select under each patch's scalar table.
/// @param comm Communicator whose ranks all take part in the read.
/// @return Parsed Configuration for field on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, std::string_view field,
                                        mpi::CommView comm);

} // namespace krona::boundary::scalar
