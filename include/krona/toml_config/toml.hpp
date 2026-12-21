#pragma once

#include <krona/mpi/error.hpp>

#if __has_include(<toml++/toml.hpp>)
#include <toml++/toml.hpp>
#elif __has_include(<toml++/toml.h>)
#include <toml++/toml.h>
#elif __has_include(<toml.hpp>)
#include <toml.hpp>
#else
#error "Configuration parsing requires toml++"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace krona::toml_config {

/// @brief Reads and validates TOML values, prefixing all fatal errors with a context label.
/// @details All methods are local (no MPI communication). `parse_text()` and `parse_file()` trap
///          exceptions via `mpi::guarded()`; field accessors call `mpi::fatal()` on schema errors
///          and may throw on allocation failure, so wrap full decoders in `mpi::guarded()`.
class TomlReader final {
public:
    /// @brief Constructs a reader with the given diagnostic prefix; stores no communicator.
    /// @param context Prefix prepended to every error message as `"<context>: <message>"`.
    explicit TomlReader(std::string context = "Configuration") : context_(std::move(context)) {}

    /// @brief Terminates the job via `mpi::fatal()` using this reader's diagnostic prefix.
    /// @param message Error description appended after `context_`.
    [[noreturn]] void error(std::string_view message) const {
        mpi::fatal(context_ + ": " + std::string{message});
    }

    /// @brief Parses TOML text locally and aborts on syntax errors.
    /// @details Supports builds both with and without `TOML_EXCEPTIONS`.
    /// @param text Raw TOML document text.
    /// @param source Optional source name (for example, a file path) shown in parse diagnostics.
    /// @return Parsed root table.
    [[nodiscard]] toml::table parse_text(std::string_view text, std::string_view source = {}) const noexcept {
        return mpi::guarded([&]() -> toml::table {
#if TOML_EXCEPTIONS
            return toml::parse(text, source);
#else
            auto result = toml::parse(text, source);
            if (!result) parse_error(result.error());
            return std::move(result).table();
#endif
        });
    }

    /// @brief Reads and parses a TOML file on the calling rank only.
    /// @details Prefer `read_broadcast()` + `parse_text()` when all MPI ranks need the same config.
    ///          Supports builds both with and without `TOML_EXCEPTIONS`.
    /// @param file Path to the TOML file.
    /// @return Parsed root table.
    [[nodiscard]] toml::table parse_file(const std::filesystem::path& file) const noexcept {
        return mpi::guarded([&]() -> toml::table {
#if TOML_EXCEPTIONS
            return toml::parse_file(file.string());
#else
            auto result = toml::parse_file(file.string());
            if (!result) parse_error(result.error());
            return std::move(result).table();
#endif
        });
    }

    /// @brief Rejects any key in `t` that is absent from both `allowed` and `ignored`.
    /// @param t Table to inspect.
    /// @param allowed Keys accepted by this decoder.
    /// @param where Optional section label prepended to the error message.
    /// @param ignored Extra keys tolerated without error (for example, keys owned by another module).
    void check_keys(const toml::table& t, 
                    std::initializer_list<std::string_view> allowed,
                    std::string_view where = {},
                    std::initializer_list<std::string_view> ignored = {}) const {
        for (const auto& [key, node] : t) {
            (void)node;
            const auto name = key.str();
            if (std::find(allowed.begin(), allowed.end(), name) != allowed.end() ||
                std::find(ignored.begin(), ignored.end(), name) != ignored.end()) continue;
            const auto prefix = where.empty() ? std::string{} : std::string{where} + ": ";
            error(prefix + "unexpected key '" + std::string{name} + "'");
        }
    }

    /// @brief Resolves one spelling of a key and aborts if both `canonical` and `alternate` are present.
    /// @param t Table to inspect.
    /// @param canonical Preferred key name.
    /// @param alternate Legacy or alternate key name.
    /// @return `alternate` when only it is present; otherwise `canonical` (including when neither exists).
    [[nodiscard]] std::string_view alias(const toml::table& t, 
                                         std::string_view canonical, 
                                         std::string_view alternate) const {
        if (t.contains(canonical) && t.contains(alternate))
            error("duplicate parameter aliases for '" + std::string{canonical} + "'");
        return t.contains(canonical) || !t.contains(alternate) ? canonical : alternate;
    }

    /// @brief Borrows a child table from `t`; returns a shared empty table if absent and optional.
    /// @param t Parent table.
    /// @param key Key name to look up.
    /// @param required If `true`, aborts when `key` is missing (defaults to `false`).
    /// @return Borrowed table reference (valid while `t` stays alive, or forever for the empty fallback).
    [[nodiscard]] const toml::table& table(const toml::table& t, 
                                           std::string_view key, 
                                           bool required = false) const {
        static const toml::table empty;
        const auto* node = t.get(key);
        if (!node && !required) return empty;
        if (!node || !node->is_table()) expected(key, "a table");
        return *node->as_table();
    }

    /// @brief Borrows a child array from `t`; returns a shared empty array if absent and optional.
    /// @param t Parent table.
    /// @param key Key name to look up.
    /// @param required If `true`, aborts when `key` is missing (defaults to `true`).
    /// @return Borrowed array reference (valid while `t` stays alive, or forever for the empty fallback).
    [[nodiscard]] const toml::array& array(const toml::table& t, 
                                           std::string_view key, 
                                           bool required = true) const {
        static const toml::array empty;
        const auto* node = t.get(key);
        if (!node && !required) return empty;
        if (!node || !node->is_array()) expected(key, "an array");
        return *node->as_array();
    }

    /// @brief Reads a required string, preserving empty strings and embedded NUL bytes.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @return String value stored at `key`.
    [[nodiscard]] std::string string(const toml::table& t, std::string_view key) const {
        const auto value = t[key].value<std::string>();
        if (!value) expected(key, "a string");
        return *value;
    }

    /// @brief Reads an optional string, returning `fallback` only when `key` is absent.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default returned if `key` is not present in `t`.
    /// @return Parsed string value or `fallback`.
    [[nodiscard]] std::string string(const toml::table& t, std::string_view key, std::string fallback) const {
        return t.contains(key) ? string(t, key) : std::move(fallback);
    }

    /// @brief Reads a required non-empty string containing no embedded NUL bytes.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @return Validated non-empty string.
    [[nodiscard]] std::string nonempty_string(const toml::table& t, std::string_view key) const {
        return checked_string(string(t, key), key);
    }

    /// @brief Reads an optional non-empty string without embedded NUL bytes.
    /// @details `fallback` is also checked when `key` is absent.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default returned if `key` is absent (must itself be non-empty and NUL-free).
    /// @return Validated non-empty string.
    [[nodiscard]] std::string nonempty_string(const toml::table& t, std::string_view key, std::string fallback) const {
        return checked_string(string(t, key, std::move(fallback)), key);
    }

    /// @brief Reads a required finite number; TOML integers are accepted as numbers.
    /// @details Rejects strings, booleans, `NaN`, and `Inf`.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @return Finite numeric value converted to `double`.
    [[nodiscard]] double number(const toml::table& t, std::string_view key) const {
        const auto node = t[key];
        const auto value = node.value<double>();
        if (!node.is_number() || !value || !std::isfinite(*value))
            expected(key, "a finite number");
        return *value;
    }

    /// @brief Reads an optional finite number, returning `fallback` only when `key` is absent.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default returned if `key` is not present in `t`.
    /// @return Finite numeric value or `fallback`.
    [[nodiscard]] double number(const toml::table& t, std::string_view key, double fallback) const {
        return t.contains(key) ? number(t, key) : fallback;
    }

    /// @brief Reads a required finite number accepted under either `canonical` or `alternate`.
    /// @details Aborts if both keys exist or if neither exists.
    /// @param t Table to read from.
    /// @param canonical Preferred key name.
    /// @param alternate Alternate key name.
    /// @return Finite numeric value converted to `double`.
    [[nodiscard]] double number(const toml::table& t, std::string_view canonical, std::string_view alternate) const {
        return number(t, alias(t, canonical, alternate));
    }

    /// @brief Reads a required TOML boolean without converting numbers or strings.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @return Boolean value stored at `key`.
    [[nodiscard]] bool boolean(const toml::table& t, std::string_view key) const {
        const auto value = t[key].value<bool>();
        if (!value) expected(key, "a boolean");
        return *value;
    }

    /// @brief Reads an optional TOML boolean, returning `fallback` only when `key` is absent.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default returned if `key` is not present in `t`.
    /// @return Boolean value or `fallback`.
    [[nodiscard]] bool boolean(const toml::table& t, std::string_view key, bool fallback) const {
        return t.contains(key) ? boolean(t, key) : fallback;
    }

    /// @brief Reads a required integer fitting in `T`; TOML floating-point values are rejected.
    /// @tparam T Integral destination type other than `bool` (default `std::int64_t`).
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @return Integer value converted to `T` after range checking.
    template<std::integral T = std::int64_t> requires (!std::same_as<T, bool>)
    [[nodiscard]] T integer(const toml::table& t, std::string_view key) const {
        const auto node = t[key];
        const auto value = node.value<std::int64_t>();
        if (!node.is_integer() || !value)
            expected(key, "an integer in the destination type's range");
        if constexpr (std::is_unsigned_v<T>) {
            if (*value < 0 || static_cast<std::uint64_t>(*value) > std::numeric_limits<T>::max())
                expected(key, "an integer in the destination type's range");
        } else {
            if (*value < std::numeric_limits<T>::lowest() || *value > std::numeric_limits<T>::max())
                expected(key, "an integer in the destination type's range");
        }
        return static_cast<T>(*value);
    }

    /// @brief Reads an optional integer, returning `fallback` only when `key` is absent.
    /// @tparam T Integral destination type other than `bool`.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default returned if `key` is not present in `t`.
    /// @return Checked integer value or `fallback`.
    template<std::integral T> requires (!std::same_as<T, bool>)
    [[nodiscard]] T integer(const toml::table& t, std::string_view key, T fallback) const {
        return t.contains(key) ? integer<T>(t, key) : fallback;
    }

    /// @brief Reads an optional integer and requires the result (including `fallback`) to be `> 0`.
    /// @tparam T Integral destination type other than `bool`.
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default used if `key` is absent (also checked for positivity).
    /// @return Strictly positive integer value.
    template<std::integral T> requires (!std::same_as<T, bool>)
    [[nodiscard]] T positive_integer(const toml::table& t, std::string_view key, T fallback) const {
        const auto value = integer(t, key, fallback);
        if (value <= 0) expected(key, "a positive integer");
        return value;
    }

    /// @brief Reads a required array of exactly `N` finite numbers (integers accepted).
    /// @tparam N Required number of elements (default `3`).
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @return Fixed-size array of `N` finite `double` values.
    template<std::size_t N = 3>
    [[nodiscard]] std::array<double, N> vector(const toml::table& t, std::string_view key) const {
        const auto& values = array(t, key);
        if (values.size() != N)
            expected(key, "an array of " + std::to_string(N) + " finite numbers");
        std::array<double, N> result{};
        for (std::size_t i = 0; i < N; ++i) {
            const auto value = values[i].value<double>();
            if (!values[i].is_number() || !value || !std::isfinite(*value))
                error("'" + std::string{key} + "[" + std::to_string(i) + "]' must be a finite number");
            result[i] = *value;
        }
        return result;
    }

    /// @brief Reads an optional array of `N` finite numbers, returning `fallback` only when `key` is absent.
    /// @tparam N Required number of elements (default `3`).
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default returned if `key` is not present in `t`.
    /// @return Fixed-size array of `N` finite `double` values or `fallback`.
    template<std::size_t N = 3>
    [[nodiscard]] std::array<double, N> vector(const toml::table& t, std::string_view key, std::array<double, N> fallback) const {
        return t.contains(key) ? vector<N>(t, key) : fallback;
    }

    /// @brief Reads a required string and maps it to one of the listed values by exact match.
    /// @tparam E Mapped result type (typically an enum).
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param choices List of `(name, value)` pairs; aborts if the string does not match any entry.
    /// @return Mapped value for the matched entry.
    template<class E>
    [[nodiscard]] E choice(const toml::table& t, std::string_view key,
                           std::initializer_list<std::pair<std::string_view, E>> choices) const {
        return selected(string(t, key), key, choices);
    }

    /// @brief Reads an optional string and maps it to one of the listed values by exact match.
    /// @details `fallback` is also matched against `choices` when `key` is absent.
    /// @tparam E Mapped result type (typically an enum).
    /// @param t Table to read from.
    /// @param key Key name to look up.
    /// @param fallback Default string used when `key` is absent (must match an entry in `choices`).
    /// @param choices List of `(name, value)` pairs; aborts if no entry matches.
    /// @return Mapped value for the matched entry.
    template<class E>
    [[nodiscard]] E choice(const toml::table& t, std::string_view key, std::string fallback,
                           std::initializer_list<std::pair<std::string_view, E>> choices) const {
        return selected(string(t, key, std::move(fallback)), key, choices);
    }

private:
    /// @brief Aborts with `"<key> must be <type>"` formatted through `error()`.
    /// @param key Name of the invalid or missing key.
    /// @param type Expected value description.
    [[noreturn]] void expected(std::string_view key, std::string_view type) const {
        error("'" + std::string{key} + "' must be " + std::string{type});
    }

    /// @brief Formats a `toml::parse_error` (used when `TOML_EXCEPTIONS` is disabled) and aborts.
    /// @param cause Parse error returned by `toml++`.
    [[noreturn]] void parse_error(const toml::parse_error& cause) const {
        std::ostringstream message;
        message << cause;
        error(message.str());
    }

    /// @brief Ensures `value` is non-empty and contains no embedded NUL byte.
    /// @param value String value to validate.
    /// @param key Key name reported on failure.
    /// @return Validated string.
    [[nodiscard]] std::string checked_string(std::string value, std::string_view key) const {
        if (value.empty() || value.find('\0') != std::string::npos)
            expected(key, "a nonempty string without embedded NULs");
        return value;
    }

    /// @brief Finds an exact match for `value` in `choices` or aborts via `error()`.
    /// @tparam E Mapped result type.
    /// @param value String selected from the table or fallback.
    /// @param key Key name reported on mismatch.
    /// @param choices Allowed `(name, value)` mappings.
    /// @return Value associated with the matching name.
    template<class E>
    [[nodiscard]] E selected(const std::string& value, std::string_view key,
                             std::initializer_list<std::pair<std::string_view, E>> choices) const {
        for (const auto& [name, code] : choices)
            if (value == name) return code;
        error("unsupported " + std::string{key} + " '" + value + "'");
    }

    std::string context_; ///< Diagnostic prefix prepended to every fatal error message.
};

} // namespace krona::toml_config
