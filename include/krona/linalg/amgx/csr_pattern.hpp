#pragma once

#include <krona/linalg/amgx/distribution.hpp>
#include <krona/linalg/csr_input.hpp>

#include <algorithm>
#include <limits>

namespace krona::linalg {

/// @brief Immutable CSR graph kept in original assembly order, shared by matrices with the same stencil.
/// @tparam Exec Kokkos execution space whose memory space holds the optional device identity map.
template<class Exec = execution::ExecutionSpace>
class CsrPattern {
public:
    using execution_space = Exec;
    using memory_space = typename Exec::memory_space;
    using permutation_type = Kokkos::View<const std::size_t*, memory_space>;

    /// @brief Collectively builds a CSR pattern, preserving the order of the input entries.
    /// @param distribution Ownership and local ordering of rows across MPI ranks.
    /// @param offsets Offsets into columns, one per owned row plus a final offset.
    ///                The first offset is 0 and the final offset is columns.size().
    /// @param columns Original global column IDs in CSR order, including remote columns.
    ///                Each column ID must be unique within its row.
    /// @param exec Execution space instance used to upload the optional device mapping.
    /// @param keep_input_mapping Store the identity input-to-entry mapping on the host
    ///                           and device for the common linalg interface.
    ///                           Required when calling set_values() or set_values_async().
    CsrPattern(const Distribution<Exec>& distribution, std::span<const std::size_t> offsets,
               std::span<const GlobalOrdinal> columns, const Exec& exec = {}, bool keep_input_mapping = true)
        : distribution_(distribution), data_(mpi::guarded([&] {
            mpi::require(offsets.size() == distribution.local_size() + 1 && offsets.front() == 0 &&
                         offsets.back() == columns.size() && std::is_sorted(offsets.begin(), offsets.end()),
                         "Linalg: invalid CSR offsets");
            constexpr auto limit = std::numeric_limits<LocalOrdinal>::max();
            mpi::require(columns.size() < static_cast<std::size_t>(limit) &&
                         distribution.global_size() < static_cast<std::uint64_t>(limit),
                         "Linalg: CSR size exceeds AmgX int limits");

            auto data = std::make_shared<Data>();
            data->offsets.assign(offsets.begin(), offsets.end());
            data->columns.assign(columns.begin(), columns.end());
            data->partition = distribution.rows().partition_offsets();

            std::vector<GlobalOrdinal> row_columns;
            for (std::size_t row = 0; row < distribution.local_size(); ++row) {
                const auto entries = columns.subspan(offsets[row], offsets[row + 1] - offsets[row]);
                row_columns.assign(entries.begin(), entries.end());
                std::sort(row_columns.begin(), row_columns.end());
                mpi::require(std::adjacent_find(row_columns.begin(), row_columns.end()) == row_columns.end(),
                             "Linalg: duplicate CSR column in a row");
            }

            data->dense_columns = distribution.rows().resolve(columns);
            if (data->partition.size() > 2) {
                // AmgX compacts referenced local column indices during partition-offset upload.
                const auto first = distribution.rows().first_row();
                std::vector<bool> referenced(distribution.local_size());
                const auto end = first + static_cast<std::int64_t>(referenced.size());
                for (const auto column : data->dense_columns)
                    if (column >= first && column < end) referenced[static_cast<std::size_t>(column - first)] = true;
                mpi::require(std::ranges::all_of(referenced, [](bool value) { return value; }),
                             "Linalg: AmgX distributed CSR must reference every owned column on its owner");
            }

            data->keep_input_mapping = keep_input_mapping;
            if (keep_input_mapping) {
                data->host_input.resize(columns.size());
                Kokkos::View<std::size_t*, memory_space> device(
                    Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "linalg/input_to_entry"), columns.size());
                auto host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, device);
                for (std::size_t i = 0; i < columns.size(); ++i) host(i) = data->host_input[i] = i;
                Kokkos::deep_copy(exec, device, host);
                exec.fence("Linalg: CSR input mapping ready");
                data->device_input = device;
            }
            return data;
        })) {}

    /// @brief Convenience overload constructing a pattern from a `CsrInput` container.
    /// @param distribution Ownership and local ordering of rows across MPI ranks.
    /// @param input Host CSR offsets and global column IDs.
    /// @param exec Execution space instance used to upload the optional identity map.
    /// @param keep_input_mapping Retain identity input-to-entry maps for `set_values*()`.
    CsrPattern(const Distribution<Exec>& distribution, const CsrInput& input, const Exec& exec = {},
               bool keep_input_mapping = true)
        : CsrPattern(distribution, input.row_offsets, input.column_gids, exec, keep_input_mapping) {}

    /// @brief Returns the number of stored entries on this rank.
    /// @return Local nonzero count.
    [[nodiscard]] std::size_t local_nonzeros() const noexcept { return data_->columns.size(); }
    /// @brief Returns the owned row distribution backing this pattern.
    /// @return Const reference to the distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    /// @brief Checks whether both patterns share the exact same underlying graph data.
    /// @param other Pattern to compare with.
    /// @return `true` if both share the same `std::shared_ptr<const Data>`.
    [[nodiscard]] bool shares_graph(const CsrPattern& other) const noexcept { return data_ == other.data_; }
    /// @brief Reports whether identity input-to-entry mappings were retained.
    /// @return `true` if `set_values*()` and `input_to_entry()` may be called.
    [[nodiscard]] bool has_input_mapping() const noexcept { return data_->keep_input_mapping; }
    
    /// @brief Returns local CSR row offsets in `int` form for AmgX upload.
    /// @return Borrowed host span of length `local_size() + 1`.
    [[nodiscard]] std::span<const int> row_offsets() const noexcept { return data_->offsets; }
    /// @brief Returns dense 64-bit global AmgX column numbers in assembly order.
    /// @return Borrowed host span of length `local_nonzeros()`.
    [[nodiscard]] std::span<const std::int64_t> dense_columns() const noexcept { return data_->dense_columns; }
    /// @brief Returns global row offsets across active (non-empty) MPI ranks.
    /// @return Borrowed host span starting at `0` and ending at `global_size()`.
    [[nodiscard]] std::span<const std::int64_t> partition_offsets() const noexcept { return data_->partition; }

    /// @brief Returns a host callable mapping `(owned_row, global_column)` to its entry slot.
    /// @return Host lookup functor `(std::size_t row, GlobalOrdinal gid) -> std::size_t`.
    [[nodiscard]] auto host_entry_lookup() const {
        return [data = data_](std::size_t row, GlobalOrdinal gid) {
            mpi::require(row < data->offsets.size() - 1, "Linalg: entry lookup row is not owned");
            const auto first = data->columns.begin() + data->offsets[row];
            const auto last = data->columns.begin() + data->offsets[row + 1];
            const auto entry = std::find(first, last, gid);
            mpi::require(entry != last, "Linalg: requested entry is absent from the CSR graph");
            return static_cast<std::size_t>(entry - data->columns.begin());
        };
    }

    /// @brief Returns the managed device identity map (`map(i) == i`).
    /// @return Read-only device permutation view.
    [[nodiscard]] permutation_type input_to_entry() const {
        mpi::require(has_input_mapping(), "Linalg: original CSR input mapping was disabled");
        return data_->device_input;
    }

    /// @brief Returns the host identity map (`map[i] == i`).
    /// @return Borrowed host span of length `local_nonzeros()`.
    [[nodiscard]] std::span<const std::size_t> host_input_to_entry() const {
        mpi::require(has_input_mapping(), "Linalg: original CSR input mapping was disabled");
        return data_->host_input;
    }

private:
    /// @brief Shared immutable CSR storage referenced by all copies of this pattern.
    struct Data {
        std::vector<int> offsets;                 ///< Local CSR row offsets into columns, including the final offset.
        std::vector<GlobalOrdinal> columns;       ///< Original global column IDs in input order.
        std::vector<std::int64_t> dense_columns;  ///< Global AmgX column numbers in the same order as columns.
        std::vector<std::int64_t> partition;      ///< Global row offsets for active MPI ranks, including the total row count.
        std::vector<std::size_t> host_input;      ///< Optional host identity map, with host_input[i] == i.
        permutation_type device_input;            ///< Optional device identity map, with device_input(i) == i.
        bool keep_input_mapping = false;          ///< Whether the input-to-entry maps are available.
    };

    Distribution<Exec> distribution_;     ///< Shared owned row distribution.
    std::shared_ptr<const Data> data_;    ///< Shared immutable graph and mapping data.
};

} // namespace krona::linalg
