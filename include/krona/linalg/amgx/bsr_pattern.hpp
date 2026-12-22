#pragma once

#include <krona/linalg/amgx/csr_pattern.hpp>

namespace krona::linalg {

/// @brief Interprets a CSR graph as a graph of fixed-size dense blocks.
/// @tparam Exec Kokkos execution space used by both the block and scalar maps.
/// @details A graph entry stands for one dense block. The expanded map gives every component
/// its own scalar ID for vectors and solvers. Copies share the graph, entry map, and maps.
template<class Exec = execution::ExecutionSpace>
class BsrPattern {
public:
    using execution_space = Exec;
    using memory_space = typename CsrPattern<Exec>::memory_space;

    /// @brief Builds a block pattern and collectively expands its owned distribution.
    /// @param block_graph One row and column ID per block row or column.
    /// @param block_size Number of rows and columns in each dense block, equal on every rank.
    BsrPattern(const CsrPattern<Exec>& block_graph, LocalOrdinal block_size)
        : graph_(block_graph), distribution_(block_graph.distribution().expanded(checked_size(block_size))), block_size_(block_size) {
        const std::size_t per_block = static_cast<std::size_t>(block_size_)*static_cast<std::size_t>(block_size_);
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<LocalOrdinal>::max());
        mpi::require(graph_.local_nonzeros() < limit / per_block &&
                     block_distribution().global_size() <= limit / static_cast<std::size_t>(block_size_),
                     "Linalg: BSR dimensions exceed AmgX int limits");
    }

    /// @brief Returns the underlying block-row CSR graph.
    /// @return Const reference to `graph_`.
    [[nodiscard]] const CsrPattern<Exec>& block_graph() const noexcept { return graph_; }

    /// @brief Returns the owned map with one local position per block row.
    /// @return Const reference to the block distribution.
    [[nodiscard]] const Distribution<Exec>& block_distribution() const noexcept { return graph_.distribution(); }
    /// @brief Returns the expanded scalar-DOF map used by vectors and solvers.
    /// @return Const reference to the scalar distribution (components grouped within each block row).
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    /// @brief Returns the square dense block dimension `B`.
    /// @return Block width/height `B`.
    [[nodiscard]] LocalOrdinal block_size() const noexcept { return block_size_; }
    /// @brief Counts stored dense blocks on this rank (including blocks holding zeros).
    /// @return Local block entry count.
    [[nodiscard]] std::size_t local_nonzeros() const noexcept { return graph_.local_nonzeros(); }
    /// @brief Counts stored scalar entries across all local blocks (`local_nonzeros() * B * B`).
    /// @return Total local scalar coefficient count.
    [[nodiscard]] std::size_t local_values() const noexcept
    { return local_nonzeros()*static_cast<std::size_t>(block_size_)*static_cast<std::size_t>(block_size_); }

    /// @brief Checks whether a scalar graph identifies the same block entry slots.
    /// @param other Block CSR graph to compare with.
    /// @return `true` if both wrap the same underlying graph data.
    [[nodiscard]] bool shares_graph(const CsrPattern<Exec>& other) const noexcept {
        return graph_.shares_graph(other);
    }
    /// @brief Reports whether input-to-entry identity mappings were retained.
    /// @return `true` if `set_values()` and `input_to_entry()` are available.
    [[nodiscard]] bool has_input_mapping() const noexcept { return graph_.has_input_mapping(); }
    /// @brief Returns the device identity map from input block index to stored block slot.
    /// @return Managed read-only device view.
    [[nodiscard]] auto input_to_entry() const { return graph_.input_to_entry(); }
    /// @brief Returns the host identity map from input block index to stored block slot.
    /// @return Borrowed host span.
    [[nodiscard]] std::span<const std::size_t> host_input_to_entry() const { return graph_.host_input_to_entry(); }

private:
    /// @brief Validates that `size > 0` and `size * size` fits in AmgX's 32-bit `LocalOrdinal`.
    /// @param size Candidate block dimension.
    /// @return Validated block dimension.
    static LocalOrdinal checked_size(LocalOrdinal size) {
        mpi::require(size > 0, "Linalg: nonpositive component count");
        mpi::require(size <= std::numeric_limits<LocalOrdinal>::max()/size,
                     "Linalg: squared block size exceeds AmgX int limits");
        return size;
    }
    CsrPattern<Exec> graph_;          ///< Shared block-row CSR graph.
    Distribution<Exec> distribution_; ///< Expanded scalar-DOF distribution for vectors and solvers.
    LocalOrdinal block_size_;         ///< Square dense block dimension `B`.
};

} // namespace krona::linalg