#pragma once

#include "../field_snapshot.hpp"
#include "../flow_snapshot.hpp"

#include <krona/fields/pack.hpp>
#include <krona/transport/incompressible/config.hpp>

#include <algorithm>
#include <limits>
#include <optional>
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
/// @return Snapshot metadata or a zero step for uniform initialization.
template<class Exec, class Pressure, class Velocity>
io::solver_fields::Step initialize_fields(const Exec& exec, const transport::incompressible::InitialOptions& initial,
                                          const io::solver_mesh::BlockLayout& block, mpi::CommView comm,
                                          Pressure pressure, Velocity velocity, std::optional<Pressure> temperature) {
    if (initial.snapshot.empty()) {
        Kokkos::deep_copy(exec, pressure.component(0), initial.pressure);
        for (std::size_t i = 0; i < 3; ++i)
            Kokkos::deep_copy(exec, velocity.component(static_cast<int>(i)), initial.velocity[i]);
        if (temperature) Kokkos::deep_copy(exec, temperature->component(0), initial.temperature);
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
    std::optional<decltype(hp)> ht;
    if (temperature) {
        const auto t = Kokkos::subview(temperature->component(0), owned);
        ht.emplace(Kokkos::create_mirror_view(Kokkos::WithoutInitializing, t));
        requests.push_back({"temperature", 1, {ht->data(), count}});
    }
    const auto step = read_initial_snapshot<StorageReal>(initial.snapshot, block, comm, requests);
    if (temperature) {
        const auto values = requests.back().owned;
        mpi::require(std::all_of(values.begin(), values.end(), [](StorageReal t) { return t > 0; }),
                     "Incompressible flow: initial temperature must be positive");
        const auto t = Kokkos::subview(temperature->component(0), owned);
        Kokkos::deep_copy(exec, t, *ht);
    }
    Kokkos::deep_copy(exec, p, hp);
    Kokkos::deep_copy(exec, u, hu);
    fields::copy_from_dofs(exec, u, velocity);
    return step;
}

/// @brief Writes corrected owned pressure and Cartesian velocity without stale ghost or boundary values.
/// @tparam Exec Execution space of the solution fields.
/// @tparam Pressure Scalar field view.
/// @tparam Velocity Three-component field view.
/// @param exec Execution instance shared with SIMPLE.
/// @param path Destination HDF5 file.
/// @param block Local block of the imported mesh.
/// @param comm Communicator of the mesh.
/// @param pressure Static pressure field.
/// @param velocity Cartesian velocity field.
/// @param temperature Optional absolute temperature field.
/// @param step Accepted physical step or steady iteration metadata.
template<class Exec, class Pressure, class Velocity>
void write_solution(const Exec& exec, const std::filesystem::path& path, const io::solver_mesh::BlockLayout& block,
                    mpi::CommView comm, Pressure pressure, Velocity velocity,
                    std::optional<Pressure> temperature, io::solver_fields::Step step) {
    using namespace io::solver_fields;
    const auto count = static_cast<std::size_t>(block.owned_cells.count);
    auto p = stage_owned(exec, pressure.component(0), count);
    std::optional<decltype(p)> t;
    if (temperature) t.emplace(stage_owned(exec, temperature->component(0), count));
    const auto u = stage_velocity(exec, fields::pack(velocity), count);
    std::vector<WriteField> output{
        WriteField{"pressure", Location::OwnedCells, 1, host_values(p)},
        WriteField{"velocity", Location::OwnedCells, 3, host_values(u)},
    };
    if (t) output.push_back({"temperature", Location::OwnedCells, 1, host_values(*t)});
    export_fields_hdf5(path, block, comm, step, output);
}

} // namespace krona::apps::incompressible_solver
