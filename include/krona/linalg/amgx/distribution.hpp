#pragma once

#include <krona/execution/types.hpp>
#include <krona/linalg/indices.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace krona::linalg {
namespace amgx {

/// @brief Stores the original global row IDs and maps them to dense, rank-contiguous AmgX row numbers.
class RowDistribution {
public:
    /// @brief Collectively builds the row mapping, preserving the order of `owned_gids` on each rank.
    /// @param owned_gids Globally unique nonnegative IDs owned by this rank (empty allowed).
    /// @param comm Live communicator shared by all ranks (including empty ones).
    RowDistribution(std::span<const GlobalOrdinal> owned_gids, mpi::CommView comm);

    /// @brief Returns the borrowed MPI communicator (including empty ranks).
    /// @return Borrowed `mpi::CommView`.
    mpi::CommView comm() const noexcept { return comm_; }
    /// @brief Returns the original global row IDs owned by this rank.
    /// @return Borrowed span in local row order.
    std::span<const GlobalOrdinal> owned_gids() const noexcept { return owned_gids_; }
    /// @brief Returns the total number of owned rows across all ranks.
    /// @return Global row count.
    std::int64_t global_size() const noexcept { return offsets_.back(); }
    /// @brief Returns the first dense AmgX row number assigned to this rank.
    /// @return Starting global offset.
    std::int64_t first_row() const noexcept { return offsets_[static_cast<std::size_t>(comm_.rank())]; }

    /// @brief Returns the row offsets for the AmgX communicator, excluding ranks with no rows.
    /// @return Monotonically increasing offsets starting at `0` and ending at `global_size()`.
    [[nodiscard]] std::vector<std::int64_t> partition_offsets() const;

    /// @brief Collectively maps column GIDs to dense AmgX row numbers in input order.
    /// @param columns Global column IDs referenced by this rank's rows.
    /// @return Dense 64-bit AmgX row numbers matching `columns` position-for-position.
    [[nodiscard]] std::vector<std::int64_t> resolve(std::span<const GlobalOrdinal> columns) const;

private:
    mpi::CommView comm_;                         ///< Borrowed communicator, including ranks with no owned rows.
    std::vector<GlobalOrdinal> owned_gids_;      ///< Original GIDs of this rank's rows, in local row order.
    std::vector<std::int64_t> offsets_;          ///< Prefix sums of row counts in communicator rank order (MPI_Exscan(row_count)).
    
    // Distributed lookup from original GIDs to AmgX row numbers.
    // Built only when the input GIDs differ from the AmgX numbering.
    // The entry for gid is stored on rank gid % comm_.size().
    std::vector<GlobalOrdinal> directory_gids_;  ///< Sorted lookup keys, including GIDs of rows owned by other ranks.
    std::vector<std::int64_t> directory_rows_;   ///< AmgX row number for directory_gids_[i] at the same index i.

    bool contiguous_ = false;                    ///< True if all original GIDs already match their dense row numbers.
};

} // namespace amgx

/// @brief Shares the ownership and local row ordering of a distributed AmgX system.
/// @tparam Exec Kokkos execution space associated with this distribution.
template<class Exec = execution::ExecutionSpace>
class Distribution {
public:
    using execution_space = Exec;                       ///< Kokkos execution space.
    using memory_space = typename Exec::memory_space;   ///< Associated Kokkos memory space.

    /// @brief Collectively constructs a distribution from globally unique owned GIDs.
    /// @param owned_gids Nonnegative GIDs owned by this rank (empty allowed).
    /// @param comm Live MPI communicator shared by all ranks.
    Distribution(std::span<const GlobalOrdinal> owned_gids, mpi::CommView comm)
        : data_(mpi::guarded([&] { return std::make_shared<amgx::RowDistribution>(owned_gids, comm); })) {}

    /// @brief Returns the number of rows/unknowns owned by this rank.
    /// @return Local element count.
    [[nodiscard]] std::size_t local_size() const noexcept { return data_->owned_gids().size(); }
    /// @brief Returns the total number of rows/unknowns across all ranks.
    /// @return Global element count.
    [[nodiscard]] std::uint64_t global_size() const noexcept { return static_cast<std::uint64_t>(data_->global_size()); }
    /// @brief Returns the borrowed MPI communicator.
    /// @return Borrowed `mpi::CommView`.
    [[nodiscard]] mpi::CommView communicator() const noexcept { return data_->comm(); }

    /// @brief Returns the original global ID at local position `row`.
    /// @param row Local row index in `[0, local_size())`.
    /// @return Original global ID.
    [[nodiscard]] GlobalOrdinal global_id(LocalOrdinal row) const {
        mpi::require(row >= 0 && static_cast<std::size_t>(row) < local_size(), "Linalg: invalid owned row");
        return data_->owned_gids()[static_cast<std::size_t>(row)];
    }

    /// @brief Checks whether both distributions share the exact same underlying `RowDistribution`.
    /// @param other Distribution to compare with.
    /// @return `true` if both share the same `std::shared_ptr`.
    [[nodiscard]] bool shares_map(const Distribution& other) const noexcept { return data_ == other.data_; }
    /// @brief Returns the underlying `RowDistribution` metadata.
    /// @return Const reference to `amgx::RowDistribution`.
    [[nodiscard]] const amgx::RowDistribution& rows() const noexcept { return *data_; }

    /// @brief Collectively expands each row into `components` contiguous scalar DOFs.
    /// @param components Positive number of unknowns per row (equal on every rank).
    /// @return Expanded `Distribution` (shares `*this` when `components == 1`).
    [[nodiscard]] Distribution expanded(LocalOrdinal components) const;

private:
    std::shared_ptr<const amgx::RowDistribution> data_; ///< Shared immutable row-to-AmgX mapping.
};

} // namespace krona::linalg

#include <krona/linalg/amgx/detail/expanded_distribution.hpp>
