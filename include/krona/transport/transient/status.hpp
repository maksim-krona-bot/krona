#pragma once

#include <krona/execution/types.hpp>
#include <krona/execution/utils.hpp>
#include <krona/mpi/error.hpp>

namespace krona::transport::transient {

namespace detail {

/// @brief Leading diagnostic slots in standalone and combined scalar assembly batches.
enum class Diagnostic : int {
    BadMass,   ///< A cell multiplier is nonfinite or nonpositive.
    BadState,  ///< A candidate or history value is nonfinite in computation precision.
    BadSystem, ///< A diagonal entry, coefficient, contribution or sum is unusable.
    Count      ///< Number of slots reserved for temporal assembly.
};

/// @brief Marks a diagnostic without racing with other cells reporting the same error.
/// @tparam Flags Writable device view containing the temporal diagnostic slots.
/// @param flags Flags for the open batch.
/// @param index Diagnostic slot to mark.
template<class Flags>
KOKKOS_INLINE_FUNCTION void flag(Flags flags, Diagnostic index) {
    Kokkos::atomic_exchange(&flags(static_cast<int>(index)), 1);
}

/// @brief Checks the temporal slots after the batch has been copied to the host.
/// @tparam HostFlags Host view of a standalone or combined diagnostics buffer.
/// @param host Completed diagnostic snapshot.
template<class HostFlags>
void check_flags(const HostFlags& host) {
    mpi::require(host(static_cast<int>(Diagnostic::BadMass)) == 0,
                 "Transient: cell mass must be finite and positive");
    mpi::require(host(static_cast<int>(Diagnostic::BadState)) == 0,
                 "Transient: time-layer values must be finite");
    mpi::require(host(static_cast<int>(Diagnostic::BadSystem)) == 0,
                 "Transient: nonfinite or unrepresentable contribution/target");
}

} // namespace detail

/// @brief Collects temporal assembly diagnostics for one rank and execution instance.
/// Call begin_async(), submit contributions on the same instance, then call check().
/// @tparam Exec Kokkos execution space used for the kernels and diagnostic copies.
template<class Exec = execution::ExecutionSpace>
class AssemblyStatus {
public:
    using execution_space = Exec;                        ///< Execution space used for the batch.
    using memory_space = typename Exec::memory_space;    ///< Memory space of the device flags.
    using flags_type = Kokkos::View<int*, memory_space>; ///< Writable flags passed to the kernels.
    using temporal_diagnostics = detail::Diagnostic;     ///< Diagnostic layout accepted by the transient operator.

    /// @brief Allocates reusable device flags and their host mirror.
    /// @param exec Execution instance shared with the transient operator.
    explicit AssemblyStatus(Exec exec = {}) : exec_(exec) {
        execution::require_kokkos();
        mpi::guarded([&] {
            flags_ = flags_type(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "transient/status"),
                                static_cast<int>(detail::Diagnostic::Count));
            host_ = Kokkos::create_mirror(Kokkos::WithoutInitializing, flags_);
        });
    }

    AssemblyStatus(const AssemblyStatus&) = delete;
    AssemblyStatus& operator=(const AssemblyStatus&) = delete;

    /// @brief Waits for a pending batch before releasing its flags. Use check() to report errors.
    ~AssemblyStatus() {
        if (pending_) mpi::guarded([&] { exec_.fence("Transient: pending assembly completed"); });
    }

    /// @brief Opens a batch and queues a reset of its flags.
    void begin_async() {
        execution::require_kokkos();
        mpi::require(!pending_, "Transient: assembly pending; call check()");
        pending_ = true;
        mpi::guarded([&] { Kokkos::deep_copy(exec_, flags_, 0); });
    }

    /// @brief Returns the writable diagnostics for a launch in the open batch.
    /// @param exec Execution instance on which the launch will run.
    /// @return Device view of the temporal diagnostic slots.
    [[nodiscard]] flags_type device_flags(const Exec& exec) const {
        mpi::require(pending_, "Transient: call begin_async() before adding contributions");
        mpi::require(exec == exec_, "Transient: assembly execution instance mismatch");
        return flags_;
    }

    /// @brief Waits for the local batch and reports errors through mpi::require.
    void check() {
        mpi::require(pending_, "Transient: no pending assembly");
        mpi::guarded([&] {
            Kokkos::deep_copy(exec_, host_, flags_);
            exec_.fence("Transient: assembly diagnostics ready");
        });
        pending_ = false;
        detail::check_flags(host_);
    }

    /// @brief Returns the execution instance used for resets and diagnostic copies.
    [[nodiscard]] const Exec& execution_space_instance() const noexcept { return exec_; }

    /// @brief Reports whether a batch is waiting for check().
    [[nodiscard]] bool pending() const noexcept { return pending_; }

private:
    Exec exec_;                                    ///< Execution instance shared with the kernels.
    flags_type flags_;                             ///< Writable diagnostics in execution memory.
    Kokkos::View<int*, Kokkos::HostSpace> host_;     ///< Host snapshot read by check().
    bool pending_ = false;                         ///< Whether the batch is open.
};

} // namespace krona::transport::transient
