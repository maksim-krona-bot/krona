#pragma once

#include <krona/fields/transfer.hpp>
#include <krona/io/solver_fields/hdf5.hpp>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <utility>

namespace krona::apps {

/// @brief Borrows the owned prefix on the host or queues one copy from device storage.
/// @tparam Exec Execution space of the solution fields.
/// @tparam Component Rank-one view of a field component or a packed vector.
/// @param exec Execution instance used for the copy.
/// @param component Source values on the solver mesh.
/// @param count Length of the owned prefix.
/// @return Host mirror to read after the execution instance completes.
template<class Exec, class Component>
auto stage_owned(const Exec& exec, Component component, std::size_t count) {
    const auto owned = Kokkos::subview(
        component, std::pair{std::size_t{0}, count});

    auto host = Kokkos::create_mirror_view(
        Kokkos::WithoutInitializing, Kokkos::HostSpace{}, owned);

    if (host.data() != owned.data()) {
        Kokkos::deep_copy(exec, host, owned);
    }

    return host;
}

/// @brief Borrows a contiguous rank-one host view after its queued copies have completed.
/// @tparam View Host view of the staged values.
/// @param view Owning or borrowed host view.
/// @return Read-only span valid for the lifetime of the underlying storage.
template<class View>
auto host_values(const View& view) {
    mpi::require(view.extent(0) == 0 || view.span_is_contiguous(), "Flow: output buffer is not contiguous");
    return std::span<const typename View::non_const_value_type>{view.data(), view.extent(0)};
}

/// @brief Packs owned velocities in cell-major order and completes all queued output copies.
/// @tparam Exec Execution space that owns the velocity components.
/// @tparam Velocity Pack of three Cartesian velocity components.
/// @param exec Execution instance shared with the other output fields.
/// @param velocity Velocity components in solver storage.
/// @param count Number of owned cells.
/// @return Contiguous host view with three entries per cell.
template<class Exec, class Velocity>
auto stage_velocity(const Exec& exec, const Velocity& velocity, std::size_t count) {
    mpi::require(count <= std::numeric_limits<std::size_t>::max() / 3, "Flow: output velocity is too large");
    // Pack on the execution space that owns the field, then stage the packed values once.
    using VelocityValue = typename decltype(velocity.template component<0>())::non_const_value_type;
    const Kokkos::View<VelocityValue*, typename Exec::memory_space> packed(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "flow/output_velocity"), 3 * count);
    fields::copy_to_dofs_async(exec, velocity, packed);
    const auto velocity_host = stage_owned(exec, packed, 3 * count);
    exec.fence("flow: output values ready");
    return velocity_host;
}

/// @brief Computes the first step offset for a transient solve and checks the output index range.
/// @param initial Metadata of the supplied initial state, or zero for a uniform start.
/// @param steps Number of additional physical steps.
/// @return Last accepted physical index, ignoring steady iteration counts.
inline std::uint64_t restart_offset(io::solver_fields::Step initial, std::uint64_t steps) {
    const auto offset = initial.dt > 0 ? initial.step : std::uint64_t{0};
    mpi::require(steps <= std::numeric_limits<std::uint64_t>::max() - offset,
                 "Flow: physical snapshot index overflow");
    return offset;
}

/// @brief Selects a periodic or final snapshot for an accepted physical step.
/// @param directory Output directory, empty to disable output.
/// @param final_name Filename used when periodic output is disabled.
/// @param every Interval between numbered snapshots, zero for final output only.
/// @param accepted Absolute physical step including the restart offset.
/// @param final True for the final step of this run.
/// @return Destination path, or an empty path when no snapshot is due.
inline std::filesystem::path snapshot_path(const std::filesystem::path& directory,
                                           const std::string& final_name, std::uint64_t every,
                                           std::uint64_t accepted, bool final) {
    if (directory.empty() || (!final && (!every || accepted % every != 0))) return {};
    return directory / (every ? "step_" + std::to_string(accepted) + ".h5" : final_name);
}

} // namespace krona::apps
