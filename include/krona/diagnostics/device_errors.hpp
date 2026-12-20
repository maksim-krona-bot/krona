#pragma once

#include <krona/diagnostics/device_flags.hpp>

namespace krona::diagnostics {

/// @brief Marks the current result as failed and records the error in the shared batch.
/// @tparam Group Layout that names the error flags.
/// @details Copies share the same local flag. Keep that flag alive until the evaluation ends.
template<class Group>
class DeviceErrors {
public:
    using slot_type = typename Group::slot_type; ///< Enum type used to select an error flag.

    /// @brief Connects an evaluation's local flag with the batch's shared flags.
    /// @param flags Writes the error flags for the current batch.
    /// @param failed Local flag owned by the calling thread. Start it at false for a new evaluation.
    KOKKOS_INLINE_FUNCTION DeviceErrors(DeviceFlags<Group> flags, bool& failed) noexcept
        : flags_(flags), local_failed_(&failed) {}

    /// @brief Marks the local result as failed and sets the shared error flag.
    /// @param slot Error category to record.
    /// @param message Text for handlers that report errors immediately. The batch check supplies its own text.
    KOKKOS_INLINE_FUNCTION void fail(slot_type slot, const char* /*message*/ = nullptr) const noexcept {
        *local_failed_ = true;
        flags_.set(slot);
    }

    /// @brief Tells the caller whether to skip the result of this evaluation.
    /// @return True after this evaluation records a failure.
    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool failed() const noexcept { return *local_failed_; }

private:
    DeviceFlags<Group> flags_;  ///< Shared flags for the current batch.
    bool* local_failed_;        ///< Local flag shared by copies of this handler.
};

} // namespace krona::diagnostics
