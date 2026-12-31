#include <krona/configuration/error.hpp>

#include <sstream>
#include <utility>

namespace krona::configuration {
    
namespace {

/// @brief Combines source coordinates, logical path and a human-readable problem.
/// @param source Input name.
/// @param line One-based line, or zero if unavailable.
/// @param column One-based column, or zero if unavailable.
/// @param path Logical path.
/// @param message Description of the problem.
/// @return The text of Error::what().
std::string diagnostic(const std::string& source, std::size_t line, std::size_t column,
                       const std::string& path, const std::string& message) {
    std::ostringstream text;
    text << (source.empty() ? "Configuration" : source);
    if (line) text << ':' << line << ':' << column;
    if (!path.empty()) text << ": " << path;
    text << ": " << message;
    return text.str();
}

} // namespace

Error::Error(std::string input, std::size_t row, std::size_t col, std::string key, std::string message)
    : std::runtime_error(diagnostic(input, row, col, key, message)),
      source(std::move(input)), line(row), column(col), path(std::move(key)) {}

} // namespace krona::configuration
