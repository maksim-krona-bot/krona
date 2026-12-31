#pragma once

#include <krona/configuration/error.hpp>

#if __has_include(<toml++/toml.hpp>)
#include <toml++/toml.hpp>
#elif __has_include(<toml++/toml.h>)
#include <toml++/toml.h>
#else
#include <toml.hpp>
#endif

#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace krona::configuration::detail {

/// @brief Keeps the document alive while a reader points to one of its values.
/// @details Only the root constructor creates a tree. A child shares the tree and
///          refers directly to an existing table member or array element.
struct Node {
    std::shared_ptr<const toml::table> tree; ///< Owns every TOML node in this document.
    const toml::node& data;                  ///< Current value inside the immutable tree.
    std::string path;                        ///< Logical path used in diagnostics.

    /// @brief Takes ownership of the parsed root table.
    /// @param root Complete parsed document.
    explicit Node(toml::table root)
        : tree(std::make_shared<toml::table>(std::move(root))), data(*tree) {}

    /// @brief Selects an existing child without copying its subtree.
    /// @param parent Reader that owns the containing tree.
    /// @param child Member or element in the same tree.
    /// @param child_path Full path to that member or element.
    Node(const Node& parent, const toml::node& child, std::string child_path)
        : tree(parent.tree), data(child), path(std::move(child_path)) {}

    /// @brief Throws a diagnostic using the current node's source position.
    /// @param location Current path or the path of a missing child.
    /// @param message Description of the failed check.
    [[noreturn]] void error(std::string location, std::string_view message) const {
        const auto& region = data.source();
        const std::string source = region.path ? *region.path : std::string{};
        throw Error(source, region.begin.line, region.begin.column, std::move(location), std::string{message});
    }
};

} // namespace krona::configuration::detail
