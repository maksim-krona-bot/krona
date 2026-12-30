#pragma once

#include <krona/config.hpp>
#include <krona/fields/transfer.hpp>
#include <krona/io/solver_fields/hdf5.hpp>

#include <filesystem>
#include <functional>
#include <list>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace krona::apps {

/// @brief Binds extended fields once and reads their current values on every write.
/// @details Keep the registered field storage at the same addresses through the last write.
/// The writer owns the names and staging buffers. All transfers use the solver's execution
/// instance so a single device buffer can serve every packed slice.
/// @tparam Exec Execution space shared with the solver and its boundary updates.
template<class Exec>
class SnapshotWriter {
    using Device = Kokkos::View<StorageReal*, typename Exec::memory_space>;
    using Host = Kokkos::View<StorageReal*, Kokkos::HostSpace>;
    using Location = io::solver_fields::Location;

public:
    /// @brief Binds the mesh ordering and the execution instance for a sequence of collective writes.
    /// @param exec Execution instance used to pack and copy the values.
    /// @param block Local slices of the imported solver mesh.
    SnapshotWriter(const Exec& exec, const io::solver_mesh::BlockLayout& block)
        : exec_(exec), block_(block) {}

    SnapshotWriter(const SnapshotWriter&) = delete;
    SnapshotWriter& operator=(const SnapshotWriter&) = delete;

    /// @brief Registers the owned prefix and boundary suffix without reading field values.
    /// @tparam Field Extended scalar, vector or component pack in solver mesh order.
    /// @param name Dataset name shared by the two locations.
    /// @param field Stable storage in owned, ghost and boundary order.
    template<class Field>
    void add_field(std::string_view name, const Field& field) {
        const auto pack = fields::pack(field);
        mpi::require(block_.owned_cells.count <= block_.cells.count && block_.cells.count <= pack.size() &&
                     block_.boundary_faces.count == pack.size() - block_.cells.count,
                     "Snapshot: expected one extended value per cell and boundary face");
        using Indices = std::make_index_sequence<decltype(pack)::components>;
        const auto& key = names_.emplace_back(name);
        bind(key, Location::OwnedCells, pack, 0, static_cast<std::size_t>(block_.owned_cells.count), Indices{});
        bind(key, Location::BoundaryFaces, pack, static_cast<std::size_t>(block_.cells.count),
             static_cast<std::size_t>(block_.boundary_faces.count), Indices{});
    }

    /// @brief Registers boundary data without adding a cell dataset.
    /// @tparam Field Field in boundary face order, starting at row zero.
    /// @param name Dataset name in the boundary group.
    /// @param field Stable storage for this block's boundary faces.
    template<class Field>
    void add_boundary_field(std::string_view name, const Field& field) {
        const auto pack = fields::pack(field);
        mpi::require(block_.boundary_faces.count == pack.size(), "Snapshot: incorrect boundary field length");
        using Indices = std::make_index_sequence<decltype(pack)::components>;
        const auto& key = names_.emplace_back(name);
        bind(key, Location::BoundaryFaces, pack, 0, pack.size(), Indices{});
    }

    /// @brief Refreshes the registered host spans and writes the current solution collectively.
    /// @param path Snapshot destination shared by all ranks.
    /// @param step Metadata of the accepted solution.
    /// @param comm Mesh communicator.
    void write(const std::filesystem::path& path, io::solver_fields::Step step, mpi::CommView comm) const {
        for (const auto& refresh : transfers_) refresh(exec_, scratch_);
        exec_.fence("snapshot: host fields ready");
        io::solver_fields::export_fields_hdf5(path, block_, comm, step, fields_);
    }

private:
    using Transfer = std::function<void(const Exec&, const Device&)>;

    Exec exec_;                                          ///< Instance ordering all kernels and copies.
    io::solver_mesh::BlockLayout block_;                 ///< Local mesh slices and decomposition identity.
    std::list<std::string> names_;                       ///< Stable names referenced by the HDF5 descriptors.
    Device scratch_;                                     ///< Largest packed slice on a separate device.
    std::vector<Transfer> transfers_;                    ///< Host callbacks owning the staging views.
    std::vector<io::solver_fields::WriteField> fields_;  ///< Persistent host spans in file order.

    /// @brief Registers a slice, including an empty descriptor on ranks without local rows.
    /// @tparam Pack Component pack over extended field storage.
    /// @tparam C Component indices in file order.
    /// @param name Field name within the location.
    /// @param location Destination group in the snapshot.
    /// @param pack Source components.
    /// @param start First local field entry to include.
    /// @param count Number of rows in this slice.
    template<class Pack, std::size_t... C>
    void bind(std::string_view name, Location location, const Pack& pack, std::size_t start,
              std::size_t count, std::index_sequence<C...> indices) {
        constexpr auto width = sizeof...(C);
        mpi::require(count <= std::numeric_limits<std::size_t>::max() / width, "Snapshot: field too large");
        const auto size = count * width;
        const auto* data = size ? bind_data(pack, start, count, size, indices) : nullptr;
        fields_.push_back({name, location, width, std::span<const StorageReal>{data, size}});
    }

    /// @brief Borrows contiguous host scalars and schedules refreshes for all other slices.
    /// @tparam Pack Component pack over extended field storage.
    /// @tparam C Component indices in file order.
    /// @param pack Source components with stable backing storage.
    /// @param start First row to include.
    /// @param count Nonzero number of rows.
    /// @param size Number of scalar entries in the output buffer.
    /// @return Host address valid for the lifetime of the registration.
    template<class Pack, std::size_t... C>
    const StorageReal* bind_data(const Pack& pack, std::size_t start, std::size_t count,
                                 std::size_t size, std::index_sequence<C...>) {
        constexpr bool on_host = std::is_same_v<typename Exec::memory_space, Kokkos::HostSpace>;
        if constexpr (sizeof...(C) == 1) {
            const auto first = pack.template component<0>();
            if (first.span_is_contiguous()) {
                const auto* data = first.data() + start;
                if constexpr (on_host) {
                    return data;
                } else {
                    using Source = Kokkos::View<const StorageReal*, typename Exec::memory_space,
                                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    const Source source(data, size);
                    Host host(Kokkos::view_alloc(Kokkos::WithoutInitializing, "snapshot/host"), size);
                    transfers_.emplace_back([host, source](const Exec& exec, const Device&) {
                        Kokkos::deep_copy(exec, host, source);
                    });
                    return host.data();
                }
            }
        }

        const auto rows = std::pair{start, start + count};
        const auto slice = fields::pack(Kokkos::subview(pack.template component<C>(), rows)...);
        Host host(Kokkos::view_alloc(Kokkos::WithoutInitializing, "snapshot/host"), size);
        if constexpr (on_host) {
            transfers_.emplace_back([host, slice](const Exec& exec, const Device&) {
                fields::copy_to_dofs_async(exec, slice, host);
            });
        } else {
            // Grow only during registration. No transfers are in flight between writes.
            if (scratch_.extent(0) < size) {
                scratch_ = Device{};
                scratch_ = Device(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "snapshot/packed"), size);
            }
            transfers_.emplace_back([host, slice](const Exec& exec, const Device& scratch) {
                const auto buffer = Kokkos::subview(scratch, std::pair{std::size_t{0}, host.extent(0)});
                fields::copy_to_dofs_async(exec, slice, buffer);
                Kokkos::deep_copy(exec, host, buffer);
            });
        }
        return host.data();
    }
};

} // namespace krona::apps
