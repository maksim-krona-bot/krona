#include <krona/configuration/section.hpp>
#include "detail/node.hpp"

#include <iomanip>
#include <sstream>

namespace krona::configuration {
    
namespace {

/// @brief Quotes keys that could be confused with a nested path.
/// @param parent Parent path.
/// @param key One literal child key.
/// @return Extended path.
std::string child_path(const std::string& parent, std::string_view key) {
    std::ostringstream result;
    if (!parent.empty()) result << parent << '.';
    constexpr std::string_view bare = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    if (key.empty() || key.find_first_not_of(bare) != std::string_view::npos)
        result << std::quoted(key);
    else
        result << key;
    return result.str();
}

} // namespace

std::vector<std::string> Section::keys() const {
    const auto& table = *table_.node_->data.as_table();
    std::vector<std::string> result;
    result.reserve(table.size());
    for (const auto& entry : table) result.emplace_back(entry.first.str());
    return result;
}

bool Section::contains(std::string_view key) const {
    return table_.node_->data.as_table()->contains(key);
}

std::optional<Value> Section::find(std::string_view key) {
    const auto& parent = *table_.node_;
    const auto* child = parent.data.as_table()->get(key);
    if (!child) return std::nullopt;

    read_.emplace(key);
    auto path = child_path(parent.path, key);
    return Value{std::make_shared<detail::Node>(parent, *child, std::move(path))};
}

Value Section::get(std::string_view key) {
    if (auto value = find(key)) return *value;
    table_.node_->error(child_path(table_.node_->path, key), "missing required key");
}

Section Section::section(std::string_view key) {
    return get(key).section();
}

void Section::require_all_read() const {
    const auto& parent = *table_.node_;
    for (const auto& [key, child] : *parent.data.as_table()) {
        if (read_.contains(key.str())) continue;
        const detail::Node unexpected{parent, child, child_path(parent.path, key.str())};
        unexpected.error(unexpected.path, "unexpected key");
    }
}

void Section::fail(std::string_view message) const {
    table_.fail(message);
}

} // namespace krona::configuration
