#pragma once

#include <krona/diagnostics/detail/storage.hpp>

#include <cstddef>
#include <type_traits>

namespace krona::diagnostics {

/// @brief Owns the host values from a completed batch.
/// @tparam Groups Diagnostic groups included in the report.
template<class... Groups>
class Report {
public:
    /// @brief Saves a copy of a completed batch.
    /// @param values Values already copied to the host.
    explicit Report(const detail::Storage<Groups...>& values) : values_(values) {}

    /// @brief Reads one flag or counter from a group.
    /// @tparam Group Group included in this report.
    /// @param slot A valid slot in the group.
    /// @return Value recorded for the slot when the batch finished.
    template<class Group>
    [[nodiscard]] typename Group::value_type get(typename Group::slot_type slot) const noexcept {
        static_assert((std::is_same_v<Group, Groups> || ...), "Diagnostic group is not in the report");
        const auto& group = static_cast<const detail::GroupValues<Group>&>(values_);
        return group.values[static_cast<std::size_t>(slot)];
    }

private:
    detail::Storage<Groups...> values_; ///< Values that stay valid when the status starts a new batch.
};

} // namespace krona::diagnostics
