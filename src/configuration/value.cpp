#include <krona/configuration/value.hpp>
#include <krona/configuration/section.hpp>
#include "detail/node.hpp"

#include <sstream>

namespace krona::configuration {

Kind Value::kind() const {
    switch (node_->data.type()) {
        case toml::node_type::table:          return Kind::Table;
        case toml::node_type::array:          return Kind::Array;
        case toml::node_type::string:         return Kind::String;
        case toml::node_type::integer:        return Kind::Integer;
        case toml::node_type::floating_point: return Kind::FloatingPoint;
        case toml::node_type::boolean:        return Kind::Boolean;
        case toml::node_type::date:           return Kind::Date;
        case toml::node_type::time:           return Kind::Time;
        case toml::node_type::date_time:      return Kind::DateTime;
        case toml::node_type::none:           break;
    }
    fail("invalid input node");
}

Section Value::section() const {
    if (!node_->data.is_table()) expected("a table");
    return Section{*this};
}

std::size_t Value::size() const {
    const auto* values = node_->data.as_array();
    if (!values) expected("an array");
    return values->size();
}

Value Value::at(std::size_t index) const {
    const auto* array = node_->data.as_array();
    if (!array) expected("an array");

    auto path = node_->path + "[" + std::to_string(index) + "]";
    if (index >= array->size()) node_->error(path, "array index out of range");

    const auto& element = (*array)[index];
    return Value{std::make_shared<detail::Node>(*node_, element, std::move(path))};
}

std::string Value::string() const {
    if (const auto* value = node_->data.as_string()) return value->get();
    expected("a string");
}

bool Value::boolean() const {
    if (const auto* value = node_->data.as_boolean()) return value->get();
    expected("a boolean");
}

std::int64_t Value::integer() const {
    if (const auto* value = node_->data.as_integer()) return value->get();
    expected("an integer");
}

std::double_t Value::number() const {
    if (const auto* value = node_->data.as_floating_point()) return value->get();
    if (const auto* value = node_->data.as_integer()) return static_cast<std::double_t>(value->get());
    expected("a number");
}

void Value::expected(std::string_view type) const {
    std::ostringstream message;
    message << "expected " << type << ", got " << node_->data.type();
    fail(message.str());
}

void Value::fail(std::string_view message) const {
    node_->error(node_->path, message);
}

} // namespace krona::configuration
