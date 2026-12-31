#include <krona/configuration/document.hpp>
#include "detail/node.hpp"

#include <fstream>

namespace krona::configuration {
    
namespace {

/// @brief Converts parser-specific errors to the public error type.
/// @param error Parser diagnostic.
/// @param source Original input label.
[[noreturn]] void syntax_error(const toml::parse_error& error, std::string_view source) {
    const auto position = error.source().begin;
    throw Error(std::string{source}, position.line, position.column, {}, std::string{error.description()});
}

} // namespace

Document Document::parse(std::string_view text, std::string_view source) {
    toml::table root;
#if TOML_EXCEPTIONS
    try {
        root = toml::parse(text, source);
    } catch (const toml::parse_error& error) {
        syntax_error(error, source);
    }
#else
    auto result = toml::parse(text, source);
    if (!result) syntax_error(result.error(), source);
    root = std::move(result).table();
#endif

    auto node = std::make_shared<detail::Node>(std::move(root));
    return Document{Value{std::move(node)}};
}

Document Document::read(const std::filesystem::path& file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw Error(file.string(), 0, 0, {}, "cannot open file");

    std::string text;
    char buffer[8192];
    while (input.read(buffer, sizeof(buffer)) || input.gcount() != 0)
        text.append(buffer, static_cast<std::size_t>(input.gcount()));
    if (input.bad() || !input.eof()) throw Error(file.string(), 0, 0, {}, "cannot read file");
    return parse(text, file.string());
}

Section Document::root() const {
    return root_.section();
}

} // namespace krona::configuration
