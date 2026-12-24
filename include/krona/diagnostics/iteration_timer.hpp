#pragma once

#include <chrono>

namespace krona::diagnostics {

/// @brief Measures elapsed host time for the phases of an iteration.
class IterationTimer {
    using Clock = std::chrono::steady_clock; ///< Monotonic clock used for elapsed time.
public:
    /// @brief Starts an iteration timer.
    /// @param active Enables readings of the host clock.
    explicit IterationTimer(bool active)
        : start_(active ? Clock::now() : Clock::time_point{}), previous_(start_), active_(active) {}

    /// @brief Reports whether phase timings are being collected.
    /// @return True when timing is enabled.
    [[nodiscard]] bool active() const noexcept { return active_; }

    /// @brief Marks the end of the current phase.
    /// @return Seconds since the previous marker or start, or zero when disabled.
    [[nodiscard]] double lap() {
        if (!active_) return 0;
        const auto now = Clock::now();
        const auto elapsed = std::chrono::duration<double>(now - previous_).count();
        previous_ = now;
        return elapsed;
    }

    /// @brief Reads the total iteration duration.
    /// @return Seconds since construction, or zero when disabled.
    [[nodiscard]] double total() const {
        return active_ ? std::chrono::duration<double>(Clock::now() - start_).count() : 0;
    }

private:
    Clock::time_point start_;    ///< Start of the iteration.
    Clock::time_point previous_; ///< Start of the current phase.
    bool active_;                ///< Enables observations of the host clock.
};

} // namespace krona::diagnostics
