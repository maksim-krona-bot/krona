#pragma once

#include <krona/diagnostics/device_flags.hpp>
#include <krona/diagnostics/layout.hpp>
#include <krona/diagnostics/report.hpp>
#include <krona/execution/utils.hpp>
#include <krona/mpi/error.hpp>

#include <type_traits>

namespace krona::diagnostics {

/// @brief Runs batches of diagnostic checks on one execution instance.
/// @tparam Exec Kokkos execution space that runs the kernels and copies their diagnostics.
/// @tparam Groups Distinct groups included in the batch. A group can define a host
/// check(read) function to handle the errors returned by read(slot).
/// @details Open a batch with begin_async(), submit kernels on the same execution instance,
/// then call check() before using their results. A later batch reuses the allocation.
template<class Exec, class... Groups>
class Status {
    static_assert(sizeof...(Groups) > 0, "A status must register at least one diagnostic group");

    using Storage = detail::Storage<Groups...>;                                 ///< Value containing every group's slots.
    using DeviceStorage = Kokkos::View<Storage*, typename Exec::memory_space>;  ///< Device storage of one packed value.

    static_assert(std::is_trivially_copyable_v<Storage>, "Diagnostic storage must allow direct transfer");

public:
    using execution_space = Exec;           ///< Execution space used by this status.
    using report_type = Report<Groups...>;  ///< Owning host report returned by check().

    /// @brief Allocates a reusable device buffer and its host mirror.
    /// @param exec Instance shared with the kernels in a batch.
    explicit Status(Exec exec = {}) : exec_(exec) {
        execution::require_kokkos();
        mpi::guarded([&] {
            device_ = DeviceStorage(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "diagnostics/status"), 1);
            host_ = Kokkos::create_mirror(Kokkos::WithoutInitializing, device_);
        });
    }

    Status(const Status&) = delete;
    Status& operator=(const Status&) = delete;

    /// @brief Waits for outstanding writes before releasing the borrowed device storage.
    ~Status() { if (pending_) mpi::guarded([&] { exec_.fence("Diagnostics: pending batch completed"); }); }

    /// @brief Opens a batch and queues a reset of every registered slot.
    void begin_async() {
        execution::require_kokkos();
        mpi::require(!pending_, "Diagnostics: assembly pending; call check()");
        pending_ = true;
        mpi::guarded([&] { Kokkos::deep_copy(exec_, device_, Storage{}); });
    }

    /// @brief Borrows device slots from the open batch for one registered group.
    /// @tparam Group Diagnostic layout registered with this status.
    /// @param exec Execution instance that will submit the kernel.
    /// @return Writable slots valid until check() completes the batch.
    template<class Group>
    [[nodiscard]] DeviceFlags<Group> device_flags(const Exec& exec) const {
        static_assert((std::is_same_v<Group, Groups> || ...), "Diagnostic group is not registered");
        mpi::require(pending_, "Diagnostics: call begin_async() before submitting kernels");
        mpi::require(exec == exec_, "Diagnostics: execution instance mismatch");
        // Take the address of the typed device subobject without reading its contents on the host.
        auto& group = static_cast<detail::GroupValues<Group>&>(*device_.data());
        return {group.values};
    }

    /// @brief Borrows the only group when the status was created with a single group.
    /// @param exec Execution instance that will submit the kernel.
    /// @return Writable slots for that group.
    [[nodiscard]] auto device_flags(const Exec& exec) const requires (sizeof...(Groups) == 1) {
        return (device_flags<Groups>(exec), ...);
    }

    /// @brief Reports whether a batch is open.
    /// @return True from begin_async() until check() completes it.
    [[nodiscard]] bool pending() const noexcept { return pending_; }

    /// @brief Returns the instance on which the status queues resets and copies.
    /// @return Execution instance bound to the status.
    [[nodiscard]] const Exec& execution_space_instance() const noexcept { return exec_; }

    /// @brief Copies all slots to the host, waits for the batch and runs the registered checks.
    /// @return Host report that remains valid after the next batch and status destruction.
    report_type check() {
        mpi::require(pending_, "Diagnostics: no pending assembly");
        return mpi::guarded([&] {
            Kokkos::deep_copy(exec_, host_, device_);
            exec_.fence("Diagnostics: batch ready");
            pending_ = false;
            const report_type report{host_(0)};
            (check_group<Groups>(report), ...);
            return report;
        });
    }

private:
    /// @brief Runs a group's optional host check against its slots only.
    /// @tparam Group Layout whose check is being run.
    /// @param report Host snapshot of the completed batch.
    template<class Group>
    static void check_group(const report_type& report) {
        const auto read = [&](typename Group::slot_type slot) { return report.template get<Group>(slot); };
        if constexpr (requires { Group::check(read); }) Group::check(read);
    }

    Exec exec_;                                      ///< Execution instance used for the whole batch.
    DeviceStorage device_;                           ///< Packed device slots shared by kernels.
    typename DeviceStorage::host_mirror_type host_;  ///< Reusable host mirror of the packed slots.
    bool pending_ = false;                           ///< Whether a batch is waiting for check().
};

} // namespace krona::diagnostics
