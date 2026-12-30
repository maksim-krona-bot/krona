#pragma once

#include "../field_snapshot.hpp"
#include "../flow_snapshot.hpp"
#include "../snapshot_writer.hpp"

#include <krona/fields/pack.hpp>
#include <krona/transport/incompressible/config.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace krona::apps::incompressible_solver {

/// @brief Initializes pressure and velocity from constants or the owned prefix of a snapshot.
/// @tparam Exec Execution space of both fields.
/// @tparam Pressure Writable scalar field view.
/// @tparam Velocity Writable three-component field view.
/// @param exec Execution instance shared with SIMPLE.
/// @param initial Uniform fields or a snapshot path.
/// @param block Local block of the imported mesh.
/// @param comm Communicator of the mesh.
/// @param pressure Extended pressure field.
/// @param velocity Cell or extended velocity field.
/// @param temperature Optional absolute temperature field.
/// @param nu_tilde Optional signed SA working variable.
/// @return Snapshot metadata or a zero step for uniform initialization.
template<class Exec, class Pressure, class Velocity>
io::solver_fields::Step initialize_fields(const Exec& exec, const transport::incompressible::InitialOptions& initial,
                                          const io::solver_mesh::BlockLayout& block, mpi::CommView comm,
                                          Pressure pressure, Velocity velocity, std::optional<Pressure> temperature,
                                          std::optional<Pressure> nu_tilde = {}) {
    if (initial.snapshot.empty()) {
        Kokkos::deep_copy(exec, pressure.component(0), initial.pressure);
        for (std::size_t i = 0; i < 3; ++i)
            Kokkos::deep_copy(exec, velocity.component(static_cast<int>(i)), initial.velocity[i]);
        if (temperature) Kokkos::deep_copy(exec, temperature->component(0), initial.temperature);
        if (nu_tilde) Kokkos::deep_copy(exec, nu_tilde->component(0), initial.nu_tilde);
        return {};
    }

    mpi::require(block.owned_cells.count <= std::numeric_limits<std::size_t>::max() / 3,
                 "Incompressible flow: initial velocity is too large");
    const auto count = static_cast<std::size_t>(block.owned_cells.count);
    const auto owned = std::pair{std::size_t{0}, count};
    const auto p = Kokkos::subview(pressure.component(0), owned);
    const Kokkos::View<StorageReal*, typename Exec::memory_space> u(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "incompressible/initial_velocity"), 3 * count);
    auto hp = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, p);
    auto hu = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, u);
    std::vector<InitialSnapshotField<StorageReal>> requests{
        InitialSnapshotField<StorageReal>{"pressure", 1, {hp.data(), count}},
        InitialSnapshotField<StorageReal>{"velocity", 3, {hu.data(), 3 * count}},
    };
    std::optional<decltype(hp)> ht, hq;
    const auto request = [&](const char* name, const auto& field, auto& buffer) {
        if (!field) return;
        const auto values = Kokkos::subview(field->component(0), owned);
        buffer.emplace(Kokkos::create_mirror_view(Kokkos::WithoutInitializing, values));
        requests.push_back({name, 1, {buffer->data(), count}});
    };
    request("nu_tilde", nu_tilde, hq);
    request("temperature", temperature, ht);
    const auto step = read_initial_snapshot<StorageReal>(initial.snapshot, block, comm, requests);
    if (temperature) {
        const std::span<const StorageReal> values{ht->data(), count};
        mpi::require(std::all_of(values.begin(), values.end(), [](StorageReal t) { return t > 0; }),
                     "Incompressible flow: initial temperature must be positive");
        const auto t = Kokkos::subview(temperature->component(0), owned);
        Kokkos::deep_copy(exec, t, *ht);
    }
    if (nu_tilde) Kokkos::deep_copy(exec, Kokkos::subview(nu_tilde->component(0), owned), *hq);
    Kokkos::deep_copy(exec, p, hp);
    Kokkos::deep_copy(exec, u, hu);
    fields::copy_from_dofs(exec, u, velocity);
    return step;
}

} // namespace krona::apps::incompressible_solver
