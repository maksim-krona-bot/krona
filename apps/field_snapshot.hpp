#pragma once

#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/mpi/collectives.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace krona::apps {

/// @brief Prepares the directory shared by the ranks writing field snapshots.
inline void create_snapshot_directory(const std::filesystem::path& directory, mpi::CommView comm) {
    if (comm.rank() == 0) std::filesystem::create_directories(directory);
    mpi::barrier(comm);
}

/// @brief One requested field and its writable, row-major owned-cell buffer on the host.
template<class Real>
struct InitialSnapshotField {
    std::string_view name;
    std::size_t components;
    std::span<Real> owned;
};

/// @brief Loads floating-point initial fields, taking the owned prefix of per-block cell data.
/// An owned-only dataset takes precedence when the same name occurs at both locations.
template<class Real>
io::solver_fields::Step read_initial_snapshot(const std::filesystem::path& path, 
                                              const io::solver_mesh::BlockLayout& block, 
                                              mpi::CommView comm,
                                              std::span<const InitialSnapshotField<Real>> fields) {
    using namespace io::solver_fields;
    constexpr auto native_type = std::is_same_v<Real, float> ? ValueType::Float32 : ValueType::Float64;
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
    const auto info = inspect_fields_hdf5(path, block, comm);

    using Staging = std::variant<std::monostate, std::vector<float>, std::vector<double>>;
    std::vector<Staging> staging(fields.size());
    std::vector<ReadField> requests;
    requests.reserve(fields.size());
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& field = fields[i];
        const auto find = [&](Location location) {
            return std::find_if(info.fields.begin(), info.fields.end(), [&](const FieldInfo& entry) {
                return entry.name == field.name && entry.location == location;
            });
        };
        auto entry = find(Location::OwnedCells);
        if (entry == info.fields.end()) entry = find(Location::Cells);

        const std::string label = "Initial snapshot field '" + std::string{field.name} + "'";
        mpi::require(entry != info.fields.end(), label + " is missing from owned_cells and cells");
        mpi::require(entry->components == field.components, label + " has an unexpected component count");
        mpi::require(entry->type == ValueType::Float32 || entry->type == ValueType::Float64,
                     label + " must be floating point");

        const auto rows = entry->location == Location::OwnedCells ? block.owned_cells.count : block.cells.count;
        mpi::require(field.components > 0 && rows <= std::numeric_limits<std::size_t>::max() / field.components,
                     label + " is too large for a host buffer");
        mpi::require(field.owned.size() == block.owned_cells.count * field.components,
                     label + " has an invalid owned destination size");
                     
        const auto size = static_cast<std::size_t>(rows) * field.components;
        if (entry->type == native_type && size == field.owned.size()) {
            requests.push_back({field.name, entry->location, field.components, field.owned});
        } else if (entry->type == ValueType::Float32) {
            auto& values = staging[i].template emplace<std::vector<float>>(size);
            requests.push_back({field.name, entry->location, field.components, std::span{values}});
        } else {
            auto& values = staging[i].template emplace<std::vector<double>>(size);
            requests.push_back({field.name, entry->location, field.components, std::span{values}});
        }
    }

    const auto step = import_fields_hdf5(path, block, comm, requests);
    const auto valid = [](auto value) {
        return std::isfinite(value) && std::abs(static_cast<double>(value)) <= std::numeric_limits<Real>::max();
    };
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& field = fields[i];
        const auto check = [&](auto values) {
            mpi::require(std::all_of(values.begin(), values.end(), valid),
                         "Initial snapshot field '" + std::string{field.name} + "' has unrepresentable owned values");
        };
        std::visit([&](const auto& buffer) {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(buffer)>, std::monostate>) {
                check(std::span<const Real>{field.owned});
            } else {
                const auto owned = std::span{buffer}.first(field.owned.size());
                check(owned);
                std::transform(owned.begin(), owned.end(), field.owned.begin(),
                               [](auto value) { return static_cast<Real>(value); });
            }
        }, staging[i]);
    }
    return step;
}

} // namespace krona::apps
