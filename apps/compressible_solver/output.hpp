#pragma once

#include <krona/fields/transfer.hpp>
#include <krona/io/solver_fields/hdf5.hpp>

#include <array>
#include <filesystem>
#include <span>
#include <utility>

namespace krona::apps::compressible_solver {

/// @brief Borrows the owned prefix on the host or queues one copy from device storage.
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
template<class View>
auto host_values(const View& view) {
    mpi::require(view.extent(0) == 0 || view.span_is_contiguous(), "Steady flow: output buffer is not contiguous");
    return std::span<const typename View::non_const_value_type>{view.data(), view.extent(0)};
}

/// @brief Writes an HDF5 field snapshot of the owned primitive fields and density.
template<class Exec, class Primitives, class Conserved>
void write_solution(const Exec& exec, const std::filesystem::path& path,
                    const Primitives& q, const Conserved& conserved,
                    const io::solver_mesh::BlockLayout& block, io::solver_fields::Step step, mpi::CommView comm) {
    const auto count = conserved.size();
    const auto density = stage_owned(exec, conserved.template component<0>(), count);
    const auto pressure = stage_owned(exec, q.template component<0>(), count);
    const auto temperature = stage_owned(exec, q.template component<4>(), count);
    const auto velocity = fields::pack(q.template component<1>(), q.template component<2>(), q.template component<3>());

    // Pack on the execution space that owns the field, then stage the packed values once.
    using VelocityValue = typename decltype(velocity.template component<0>())::non_const_value_type;
    const Kokkos::View<VelocityValue*, typename Exec::memory_space> packed(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "compressible_solver/output_velocity"), 3 * count);
    fields::copy_to_dofs_async(exec, velocity, packed);
    const auto velocity_host = stage_owned(exec, packed, 3 * count);
    exec.fence("compressible_solver: output values ready");

    using io::solver_fields::Location;
    using io::solver_fields::WriteField;
    const std::array output{
        WriteField{"density", Location::OwnedCells, 1, host_values(density)},
        WriteField{"pressure", Location::OwnedCells, 1, host_values(pressure)},
        WriteField{"temperature", Location::OwnedCells, 1, host_values(temperature)},
        WriteField{"velocity", Location::OwnedCells, 3, host_values(velocity_host)},
    };
    io::solver_fields::export_fields_hdf5(path, block, comm, step, output);
}

} // namespace krona::apps::compressible_solver
