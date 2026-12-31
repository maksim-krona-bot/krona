#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace krona::configuration {

/// @brief Reports a file, syntax or validation error without requiring an MPI runtime.
class Error final : public std::runtime_error {
public:
    /// @brief Builds a diagnostic with a source position and a logical path.
    /// @param source File name or label passed to the parser.
    /// @param line One-based input line, or zero when unavailable.
    /// @param column One-based input column, or zero when unavailable.
    /// @param path Path to the invalid value, or empty for a document error.
    /// @param message Description of the failure.
    Error(std::string source, std::size_t line, std::size_t column, std::string path, std::string message);

    const std::string source; ///< Name of the input.
    const std::size_t line;   ///< Line of the offending value or its parent for a missing key.
    const std::size_t column; ///< Column on that line.
    const std::string path;   ///< Logical path with zero-based array indices.
};

} // namespace krona::configuration
