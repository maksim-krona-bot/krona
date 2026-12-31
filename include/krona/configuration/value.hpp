#pragma once

#include <krona/configuration/error.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace krona::configuration {

class Document;
class Section;

namespace detail {
struct Node;
} // namespace detail

/// @brief Distinguishes input types before a decoder chooses how to read a value.
enum class Kind { Table, Array, String, Integer, FloatingPoint, Boolean, Date, Time, DateTime };

/// @brief Reads a single scalar, array or table from the document.
/// @details as<T>() converts a scalar, at() selects an array element and section()
///          opens a table. Copies keep the original document alive.
class Value {
public:
    /// @brief Returns the input type without converting the value.
    [[nodiscard]] Kind kind() const;

    /// @brief Opens a table with its own record of consumed keys.
    /// @return A fresh section, even when the same table was opened before.
    [[nodiscard]] Section section() const;

    /// @brief Returns the number of elements, rejecting non-arrays.
    [[nodiscard]] std::size_t size() const;

    /// @brief Selects one array element.
    /// @param index Zero-based position.
    /// @return The element with its indexed diagnostic path.
    [[nodiscard]] Value at(std::size_t index) const;

    /// @brief Converts a scalar, rejecting mismatched types and out-of-range numbers.
    /// @tparam T An unqualified integer, floating-point type, bool or std::string.
    /// @return An owning value. Only floating-point destinations also accept integers.
    template<class T>
    [[nodiscard]] T as() const {
        if constexpr (std::same_as<T, std::string>) {
            return string();
        } else if constexpr (std::same_as<T, bool>) {
            return boolean();
        } else if constexpr (std::integral<T>) {
            return checked_integer<T>();
        } else {
            static_assert(std::floating_point<T>, "Unsupported configuration value type");
            return checked_number<T>();
        }
    }

    /// @brief Reads an array of a fixed length with the same checks as as().
    /// @tparam T Destination scalar type.
    /// @tparam N Required number of elements.
    /// @return Converted array.
    template<class T, std::size_t N>
    [[nodiscard]] std::array<T, N> array() const {
        if (size() != N) fail("expected an array of length " + std::to_string(N));
        std::array<T, N> result{};
        for (std::size_t i = 0; i < N; ++i) result[i] = at(i).as<T>();
        return result;
    }

    /// @brief Maps a string to a typed choice using exact spelling.
    /// @tparam T Type of the mapped result.
    /// @param choices Names and corresponding values.
    /// @return The value paired with the input string.
    template<class T>
    [[nodiscard]] T choice(std::initializer_list<std::pair<std::string_view, T>> choices) const {
        const auto name = string();
        for (const auto& [key, value] : choices)
            if (name == key) return value;
        fail("unsupported choice '" + name + "'");
    }

    /// @brief Throws Error at this value's source position.
    /// @param message Consumer-specific validation failure.
    [[noreturn]] void fail(std::string_view message) const;

private:
    friend class Document;
    friend class Section;

    /// @brief Wraps a node defined in src/configuration/detail/node.hpp.
    /// @param node Shared immutable node handle.
    explicit Value(std::shared_ptr<const detail::Node> node) : node_(std::move(node)) {}

    /// @brief Checks the signed TOML integer before narrowing or changing its sign.
    /// @tparam T Destination integer type.
    /// @return The integer in the requested type.
    template<std::integral T>
    [[nodiscard]] T checked_integer() const {
        const auto value = integer();
        if constexpr (std::is_unsigned_v<T>) {
            if (value < 0 || static_cast<std::uint64_t>(value) > std::numeric_limits<T>::max())
                fail("integer outside destination range");
        } else if (value < std::numeric_limits<T>::lowest() || value > std::numeric_limits<T>::max()) {
            fail("integer outside destination range");
        }
        return static_cast<T>(value);
    }

    /// @brief Checks for nonfinite values, overflow and underflow to zero.
    /// @tparam T Destination floating-point type.
    /// @return The number in the requested precision.
    template<std::floating_point T>
    [[nodiscard]] T checked_number() const {
        const auto value = number();
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<T>::max())
            fail("expected a finite number in destination range");

        const auto result = static_cast<T>(value);
        if (result == T{0} && value != 0) fail("number underflows destination type");
        return result;
    }

    /// @brief Reports an input type mismatch at the selected node.
    /// @param type Expected value description.
    [[noreturn]] void expected(std::string_view type) const;

    /// @brief Returns a TOML string without coercion.
    [[nodiscard]] std::string string() const;
    /// @brief Returns a TOML boolean without coercion.
    [[nodiscard]] bool boolean() const;
    /// @brief Returns a signed TOML integer.
    [[nodiscard]] std::int64_t integer() const;
    /// @brief Returns a TOML float or integer as a floating-point number.
    [[nodiscard]] std::double_t number() const;

    std::shared_ptr<const detail::Node> node_; ///< Shares the input tree and preserves the diagnostic path.
};

} // namespace krona::configuration
