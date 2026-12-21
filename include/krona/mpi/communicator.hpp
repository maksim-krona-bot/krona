#pragma once

#include <mpi.h>

#include <source_location>
#include <vector>

namespace krona::mpi {

/// @brief Non-owning view of an MPI intracommunicator with cached rank and size.
/// @details Does not free the underlying handle or change its error handler.
///          Callers must keep the handle alive for as long as the view is used.
///          An empty view holds `MPI_COMM_NULL`, with `rank() == -1` and `size() == 0`.
class CommView final {
public:
    /// @brief Creates an empty view (`MPI_COMM_NULL`) without calling MPI.
    CommView() noexcept = default;

    /// @brief Borrows an MPI handle and queries its rank and size once.
    /// @details Passing `MPI_COMM_NULL` yields an empty view even when MPI is inactive.
    ///          For any non-null handle, MPI must be active.
    /// @param comm Communicator handle to borrow.
    /// @param where Source location reported if MPI queries fail.
    explicit CommView(
        MPI_Comm comm, std::source_location where = std::source_location::current()) noexcept;

    /// @brief Returns a borrowed view of `MPI_COMM_WORLD`.
    /// @param where Source location reported if querying rank/size fails.
    /// @return View wrapping `MPI_COMM_WORLD`.
    [[nodiscard]] static CommView world(std::source_location where = std::source_location::current()) noexcept;

    /// @brief Returns a borrowed view of `MPI_COMM_SELF`.
    /// @param where Source location reported if querying rank/size fails.
    /// @return View wrapping `MPI_COMM_SELF`.
    [[nodiscard]] static CommView self(std::source_location where = std::source_location::current()) noexcept;

    /// @brief Reports whether this view holds `MPI_COMM_NULL` (no MPI call).
    /// @return `true` if empty; `false` otherwise.
    [[nodiscard]] bool is_null() const noexcept { return comm_ == MPI_COMM_NULL; }

    /// @brief Returns the cached rank within this communicator (no MPI call).
    /// @return Rank in `[0, size())`, or `-1` for an empty view.
    [[nodiscard]] int rank() const noexcept { return rank_; }

    /// @brief Returns the cached number of ranks in this communicator (no MPI call).
    /// @return Communicator size, or `0` for an empty view.
    [[nodiscard]] int size() const noexcept { return size_; }

    /// @brief Returns the borrowed raw `MPI_Comm` handle.
    /// @return Underlying handle; callers must not free it.
    [[nodiscard]] MPI_Comm native() const noexcept { return comm_; }

    /// @brief Locally checks whether two live communicators contain the same ranks in the same order.
    /// @details Calls `MPI_Comm_compare` and accepts `MPI_IDENT` or `MPI_CONGRUENT`.
    ///          Both views must be non-null and MPI must be active.
    /// @param other Communicator view to compare against.
    /// @param where Source location reported on invalid handles or MPI errors.
    /// @return `true` if rank membership and ordering match; `false` otherwise.
    [[nodiscard]] bool congruent_to(
        CommView other, std::source_location where = std::source_location::current()) const noexcept;

private:
    MPI_Comm comm_ = MPI_COMM_NULL; ///< Borrowed handle, or `MPI_COMM_NULL` when empty.
    int rank_ = -1;                 ///< Cached rank from `MPI_Comm_rank`, or `-1` when empty.
    int size_ = 0;                  ///< Cached size from `MPI_Comm_size`, or `0` when empty.
};

/// @brief Owning wrapper for an MPI intracommunicator configured with `MPI_ERRORS_RETURN`.
/// @details Creation (`duplicate`, `split`) and destruction (`close`, destructor) are collective on the
///          relevant ranks. Destroy or `close()` every non-empty `Comm` before `MPI_Finalize` and never
///          during exception unwinding.
class Comm final {
public:
    /// @brief Creates an empty owner without calling MPI.
    Comm() noexcept = default;

    /// @brief Frees the owned communicator collectively via `close()`.
    /// @details Aborts if MPI is inactive or if destruction happens during exception unwinding.
    ~Comm() noexcept;

    /// @brief Communicator ownership cannot be copied.
    Comm(const Comm&) = delete;
    /// @brief Communicator ownership cannot be copy-assigned.
    Comm& operator=(const Comm&) = delete;

    /// @brief Transfers ownership locally without calling MPI; leaves `other` empty.
    /// @param other Source owner to move from.
    Comm(Comm&& other) noexcept;

    /// @brief Closes any communicator held by `*this` collectively, then transfers ownership from `other`.
    /// @param other Source owner to move from (left empty on non-self assignment).
    /// @return Reference to `*this`.
    Comm& operator=(Comm&& other) noexcept;

    /// @brief Collectively duplicates a live parent communicator.
    /// @details `MPI_Comm_dup` uses the parent's error handler; the returned `Comm` is then set to
    ///          `MPI_ERRORS_RETURN`.
    /// @param parent Live communicator to duplicate.
    /// @param where Source location reported on failure.
    /// @return Newly owned duplicate communicator.
    [[nodiscard]] static Comm duplicate(
        CommView parent, std::source_location where = std::source_location::current()) noexcept;

    /// @brief Collectively splits a live parent communicator by `color` and `key`.
    /// @details Every rank in `parent` must call `split()`, including ranks passing `MPI_UNDEFINED`
    ///          (which receive an empty `Comm`).
    /// @param parent Live parent communicator.
    /// @param color Nonnegative group identifier, or `MPI_UNDEFINED` to exclude this rank.
    /// @param key Ordering value controlling rank assignment within each color group.
    /// @param where Source location reported on failure.
    /// @return Owned subcommunicator, or an empty `Comm` when `color == MPI_UNDEFINED`.
    [[nodiscard]] static Comm split(
        CommView parent,
        int color,
        int key = 0,
        std::source_location where = std::source_location::current()) noexcept;

    /// @brief Takes ownership of a uniquely owned raw communicator handle and clears `comm`.
    /// @details Rejects predefined handles (`MPI_COMM_WORLD`, `MPI_COMM_SELF`).
    ///          Passing `MPI_COMM_NULL` returns an empty `Comm`. For a live handle, sets `MPI_ERRORS_RETURN`.
    /// @param comm Raw handle to adopt; set to `MPI_COMM_NULL` on return.
    /// @param where Source location reported on failure.
    /// @return Owner responsible for freeing the handle.
    [[nodiscard]] static Comm adopt(
        MPI_Comm& comm, std::source_location where = std::source_location::current()) noexcept;

    /// @brief Reports whether this owner holds `MPI_COMM_NULL` (no MPI call).
    /// @return `true` if empty; `false` otherwise.
    [[nodiscard]] bool is_null() const noexcept { return view_.is_null(); }

    /// @brief Returns the cached rank within this communicator (no MPI call).
    /// @return Rank in `[0, size())`, or `-1` when empty.
    [[nodiscard]] int rank() const noexcept { return view_.rank(); }

    /// @brief Returns the cached size of this communicator (no MPI call).
    /// @return Communicator size, or `0` when empty.
    [[nodiscard]] int size() const noexcept { return view_.size(); }

    /// @brief Returns a borrowed view of this communicator.
    /// @details The returned view must not outlive this `Comm` or survive a call to `close()`.
    /// @return Borrowed `CommView`.
    [[nodiscard]] CommView view() const & noexcept { return view_; }

    /// @brief Prevents borrowing a view from a temporary `Comm`.
    CommView view() const && = delete;

    /// @brief Returns the borrowed raw handle; callers must not free it.
    /// @return Underlying `MPI_Comm` handle.
    [[nodiscard]] MPI_Comm native() const & noexcept { return view_.native(); }

    /// @brief Prevents extracting a borrowed handle from a temporary `Comm`.
    MPI_Comm native() const && = delete;

    /// @brief Frees the owned communicator collectively and clears cached metadata.
    /// @details No-op when empty. Any `CommView` borrowed from this object becomes invalid.
    ///          Aborts if MPI is inactive or during exception unwinding.
    /// @param where Source location reported on failure.
    void close(std::source_location where = std::source_location::current()) noexcept;

    /// @brief Relinquishes ownership and returns the raw handle without freeing it.
    /// @details Leaves this owner empty. The caller becomes responsible for calling `MPI_Comm_free`.
    /// @return Previously owned `MPI_Comm` handle.
    [[nodiscard]] MPI_Comm release() noexcept;

    /// @brief Swaps handles and cached metadata with `other` locally (no MPI call).
    /// @param other Communicator owner to swap with.
    void swap(Comm& other) noexcept;

private:
    /// @brief Wraps an owned handle, caches metadata, and installs `MPI_ERRORS_RETURN`.
    /// @param comm Handle to own (may be `MPI_COMM_NULL`).
    /// @param where Source location reported on failure.
    Comm(MPI_Comm comm, std::source_location where) noexcept;

    CommView view_; ///< Handle plus cached rank and size.
};

/// @brief Swaps two communicator owners locally without calling MPI (ADL hook).
/// @param first First communicator owner.
/// @param second Second communicator owner.
inline void swap(Comm& first, Comm& second) noexcept {
    // Delegate to the member swap for ADL-based generic code.
    first.swap(second);
}

/// @brief Permutation of parent ranks grouped by shared-memory domain.
struct SharedMemoryRankOrder {
    std::vector<int> ranks; ///< Parent ranks, with each shared-memory group contiguous.
    int groups = 0;         ///< Number of shared-memory groups in the parent communicator.
};

/// @brief Collectively orders parent ranks by shared-memory group leader, then by parent rank.
/// @details Requires active MPI and the MPI main thread. Splits `comm` with `MPI_COMM_TYPE_SHARED`,
///          identifies each group by its smallest parent rank (leader), gathers leaders across `comm`,
///          and sorts `[0, comm.size())` by `(leader, rank)`.
/// @param comm Live intracommunicator to inspect.
/// @return Contiguous shared-memory rank permutation and group count.
[[nodiscard]] SharedMemoryRankOrder rank_order_by_shared_memory(CommView comm);

} // namespace krona::mpi