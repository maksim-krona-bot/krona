#pragma once

#include <Kokkos_Core.hpp>

namespace krona::diagnostics {

/// @brief Reports errors immediately in direct calls without a diagnostic batch.
struct AbortErrors {
    /// @brief Terminates the run with the supplied error message.
    /// @tparam Slot The caller's error enum.
    /// @param slot Error category used by handlers that record flags.
    /// @param message Null-terminated error text to report.
    template<class Slot>
    KOKKOS_INLINE_FUNCTION void fail(Slot /*slot*/, const char* message) const noexcept {
        Kokkos::abort(message);
    }

    /// @brief Reports the state of a call using immediate error handling.
    /// @return False, because fail() exits immediately.
    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool failed() const noexcept { return false; }
};

} // namespace krona::diagnostics
