#pragma once

#include <krona/configuration/section.hpp>

#include <filesystem>

namespace krona::configuration {

/// @brief Parses one immutable TOML document in the calling process.
/// @details Start with root() to open a Section. Use Section::get() for a Value
///          or Section::section() for a nested table. A reader keeps its input alive.
class Document {
public:
    /// @brief Parses text locally, translating syntax errors to Error.
    /// @param text Input bytes, needed only during this call.
    /// @param source Optional file name or diagnostic label.
    /// @return Document sharing its storage with any handles obtained from it.
    [[nodiscard]] static Document parse(std::string_view text, std::string_view source = {});

    /// @brief Reads a file on the calling process.
    /// @param file Path to a local TOML file.
    /// @return Parsed document or an Error on I/O or syntax failure.
    [[nodiscard]] static Document read(const std::filesystem::path& file);

    /// @brief Returns a new independent reader for the root table.
    [[nodiscard]] Section root() const;

private:
    /// @brief Owns the result of a successful parse.
    /// @param root Root table handle.
    explicit Document(Value root) : root_(std::move(root)) {}

    Value root_; ///< Root of the shared immutable tree.
};

} // namespace krona::configuration
