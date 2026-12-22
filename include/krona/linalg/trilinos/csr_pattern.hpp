#pragma once

#include <krona/linalg/csr_input.hpp>
#include <krona/linalg/detail/local_count.hpp>
#include <krona/linalg/trilinos/distribution.hpp>

#include <algorithm>
#include <span>
#include <string>
#include <vector>

namespace krona::linalg {

/// @brief Shares a finalized Tpetra::CrsGraph and, optionally, the input-to-native entry map.
/// @tparam Exec Kokkos execution space used by the graph and the device entry map.
/// @details The graph describes the allowed row/column pairs. Each matrix allocates its own coefficients.
/// Construction is collective. Copies share the graph and the entry map allocations.
template<class Exec = execution::ExecutionSpace>
class CsrPattern {
public:
    using execution_space = Exec;
    using memory_space = typename Exec::memory_space;
    using graph_type = typename IndexTypes<Exec>::graph_type;
    using permutation_type = Kokkos::View<const std::size_t*, typename Exec::memory_space>;

    /// @brief Builds and finalizes the graph from CSR arrays on the host.
    /// @param distribution Owned row and unknown map for the square system.
    /// @param row_offsets Offsets into column_gids in the distribution's local row order.
    /// @param column_gids Global column IDs, with unique columns within each row.
    /// @param exec Execution instance used to upload the optional entry map.
    /// @param keep_input_mapping Keep a lookup for assigning coefficients in the original input order.
    CsrPattern(const Distribution<Exec>& distribution, std::span<const std::size_t> row_offsets,
               std::span<const GlobalOrdinal> column_gids, const Exec& exec = {}, bool keep_input_mapping = true)
        : distribution_(distribution), has_input_mapping_(keep_input_mapping) {
        mpi::guarded([&] {
            const auto rows = distribution_.local_size();
            mpi::require(row_offsets.size() == rows+1 && row_offsets.front() == 0 &&
                         row_offsets.back() == column_gids.size(), "Linalg: invalid CSR offsets/extents");
            // Supply exact row capacities and validate each row before inserting column IDs.
            std::vector<std::size_t> counts(rows);
            std::vector<GlobalOrdinal> sorted;
            for (std::size_t row = 0; row < rows; ++row) {
                mpi::require(row_offsets[row] <= row_offsets[row+1] && row_offsets[row+1] <= column_gids.size(),
                             "Linalg: nonmonotone/out-of-range CSR offsets");
                counts[row] = row_offsets[row+1]-row_offsets[row];
                static_cast<void>(detail::local_count(counts[row]));
                sorted.assign(column_gids.begin()+static_cast<std::ptrdiff_t>(row_offsets[row]),
                              column_gids.begin()+static_cast<std::ptrdiff_t>(row_offsets[row+1]));
                std::sort(sorted.begin(), sorted.end());
                mpi::require(sorted.empty() || (sorted.front() >= 0 && sorted.back() < std::numeric_limits<GlobalOrdinal>::max()),
                             "Linalg: invalid column GID");
                mpi::require(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
                             "Linalg: duplicate column in a CSR row");
            }

            {
                // Ask the domain map who owns each distinct column absent on this rank.
                std::vector<GlobalOrdinal> remote;
                for (const auto gid : column_gids)
                    if (distribution_.native()->getLocalElement(gid) == Teuchos::OrdinalTraits<LocalOrdinal>::invalid())
                        remote.push_back(gid);
                std::sort(remote.begin(), remote.end());
                remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
                const auto count = detail::local_count(remote.size());
                std::vector<int> owners(remote.size());
                const auto status = distribution_.native()->getRemoteIndexList(
                    Teuchos::ArrayView<const GlobalOrdinal>(remote.data(), count),
                    Teuchos::ArrayView<int>(owners.data(), count));
                mpi::require(status == Tpetra::AllIDsPresent, "Linalg: column has no owner in the domain map");
            }

            auto graph = Teuchos::rcp(new graph_type(distribution_.native(),
                Teuchos::ArrayView<const std::size_t>(counts.data(), detail::local_count(rows))));
            for (std::size_t row = 0; row < rows; ++row) {
                if (counts[row] == 0) continue;
                graph->insertGlobalIndices(distribution_.global_id(static_cast<LocalOrdinal>(row)),
                    Teuchos::ArrayView<const GlobalOrdinal>(column_gids.data()+row_offsets[row],
                                                            detail::local_count(counts[row])));
            }
            // Tpetra builds the column map and the import plan, then stores local column IDs.
            // The column map includes remote unknowns referenced by this rank's rows.
            graph->fillComplete(distribution_.native(), distribution_.native());
            static_cast<void>(detail::local_count(graph->getColMap()->getLocalNumElements()));
            graph_ = graph;
            nonzeros_ = graph_->getLocalNumEntries();
            if (!has_input_mapping_) {
                Kokkos::fence("Linalg: native CSR preparation complete");
                return;
            }

            // Finalization can reorder entries. Find where each original input slot ended up
            // by looking up its local column ID in the finalized, sorted row.
            const auto find_entry = host_entry_lookup();
            std::vector<std::size_t> permutation(column_gids.size());
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t input = row_offsets[row]; input < row_offsets[row+1]; ++input)
                    permutation[input] = find_entry(row, column_gids[input]);
            }
            Kokkos::View<std::size_t*, typename Exec::memory_space> device(
                Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string("linalg/input_to_entry")), permutation.size());
            auto host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, device);
            for (std::size_t i = 0; i < permutation.size(); ++i) host(i) = permutation[i];
            Kokkos::deep_copy(exec, device, host);
            input_to_entry_ = device;
            host_input_to_entry_ = host;
            Kokkos::fence("Linalg: CSR preparation complete");
        });
    }

    /// @brief Convenience overload constructing a pattern from a `CsrInput` container.
    /// @param distribution Owned row/unknown map for the square system.
    /// @param input Host CSR offsets and global column IDs.
    /// @param exec Execution instance used to upload the optional entry map.
    /// @param keep_input_mapping Keep a lookup for assigning coefficients in original input order.
    CsrPattern(const Distribution<Exec>& distribution, const CsrInput& input, const Exec& exec = {}, bool keep_input_mapping = true)
        : CsrPattern(distribution, input.row_offsets, input.column_gids, exec, keep_input_mapping) {}

    /// @brief Returns the number of stored entries on this rank.
    /// @return Local nonzero count in the finalized graph.
    [[nodiscard]] std::size_t local_nonzeros() const noexcept { return nonzeros_; }
    /// @brief Reports whether original-input-to-native entry mappings were built and kept.
    /// @return `true` if `input_to_entry()` and `host_input_to_entry()` may be called.
    [[nodiscard]] bool has_input_mapping() const noexcept { return has_input_mapping_; }
    /// @brief Returns the owned row distribution backing this pattern.
    /// @return Const reference to the distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    /// @brief Checks whether both patterns share the same finalized graph and entry slot order.
    /// @param other Pattern to compare with.
    /// @return `true` if both wrap the same native graph pointer.
    [[nodiscard]] bool shares_graph(const CsrPattern& other) const noexcept {
        return graph_.getRawPtr() == other.graph_.getRawPtr();
    }

    /// @brief Returns a host callable mapping `(owned_row, global_column)` to its native entry slot.
    /// @details The callable borrows the finalized graph and aborts if the pair is absent.
    /// @return Host lookup functor `(std::size_t row, GlobalOrdinal gid) -> std::size_t`.
    [[nodiscard]] auto host_entry_lookup() const {
        const auto graph = graph_->getLocalGraphHost();
        const auto* columns = graph_->getColMap().getRawPtr();
        const auto rows = distribution_.local_size();
        return [graph, columns, rows](std::size_t row, GlobalOrdinal gid) {
            mpi::require(row < rows, "Linalg: entry lookup row is not owned");
            const auto column = columns->getLocalElement(gid);
            mpi::require(column != Teuchos::OrdinalTraits<LocalOrdinal>::invalid(),
                         "Linalg: column is absent from the finalized column map");
            auto begin = graph.row_map(row), end = graph.row_map(row+1);
            const auto limit = end;
            while (begin < end) {
                const auto middle = begin+(end-begin)/2;
                if (graph.entries(middle) < column) begin = middle+1;
                else end = middle;
            }
            mpi::require(begin < limit && graph.entries(begin) == column,
                         "Linalg: missing entry in finalized CSR row");
            return static_cast<std::size_t>(begin);
        };
    }

    /// @brief Returns the retained `RCP` to the finalized `Tpetra::CrsGraph`.
    /// @return Const reference to the native graph handle.
    [[nodiscard]] const Teuchos::RCP<const graph_type>& native() const noexcept { return graph_; }
    /// @brief Returns a managed device view mapping each original input slot to its native graph entry.
    /// @return Read-only device permutation view.
    [[nodiscard]] permutation_type input_to_entry() const {
        mpi::require(has_input_mapping_, "Linalg: original CSR input mapping was disabled");
        return input_to_entry_;
    }
    /// @brief Returns the same input-to-native mapping on the host as a span borrowed from this pattern.
    /// @return Borrowed host span of length `local_nonzeros()`.
    [[nodiscard]] std::span<const std::size_t> host_input_to_entry() const {
        mpi::require(has_input_mapping_, "Linalg: original CSR input mapping was disabled");
        return {host_input_to_entry_.data(), host_input_to_entry_.extent(0)};
    }

private:
    Distribution<Exec> distribution_;                                    ///< Shared owned row/unknown distribution.
    Teuchos::RCP<const graph_type> graph_;                               ///< Finalized native Tpetra CSR graph.
    permutation_type input_to_entry_;                                    ///< Optional device map from input slot to native slot.
    Kokkos::View<const std::size_t*, Kokkos::HostSpace> host_input_to_entry_; ///< Optional host mirror of `input_to_entry_`.
    std::size_t nonzeros_ = 0;                                           ///< Cached local nonzero count.
    bool has_input_mapping_ = true;                                      ///< True when input-to-native mappings are stored.
};

} // namespace krona::linalg