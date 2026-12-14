#include <krona/mpi/communicator.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/mpi/context.hpp>
#include <krona/mpi/error.hpp>

#include <algorithm>
#include <exception>
#include <numeric>
#include <span>
#include <utility>

namespace krona::mpi {

/// @brief Borrows a handle and queries its rank and size once.
CommView::CommView(MPI_Comm comm, std::source_location where) noexcept : comm_(comm) {
    // Empty views are valid even outside MPI's active lifetime.
    if (is_null()) return;
     
    require(is_active(),"Creating a communicator view requires active MPI", where);

    // Cache metadata without modifying the borrowed error handler.
    check(MPI_Comm_rank(comm_, &rank_), "MPI_Comm_rank", where);
    check(MPI_Comm_size(comm_, &size_), "MPI_Comm_size", where);
}

/// @brief Creates a borrowed view of the world communicator.
CommView CommView::world(std::source_location where) noexcept {
    // WORLD remains owned by MPI.
    return CommView{MPI_COMM_WORLD, where};
}

/// @brief Creates a borrowed view of the single-process communicator.
CommView CommView::self(std::source_location where) noexcept {
    // SELF remains owned by MPI.
    return CommView{MPI_COMM_SELF, where};
}

bool CommView::congruent_to(CommView other, std::source_location where) const noexcept {
    require(!is_null() && !other.is_null() && is_active(),
            "Comparing communicators requires live handles and active MPI", where);
    int relation = MPI_UNEQUAL;
    check(MPI_Comm_compare(comm_, other.comm_, &relation), "MPI_Comm_compare", where);
    return relation == MPI_IDENT || relation == MPI_CONGRUENT;
}

/// @brief Initializes an owned handle and its error handler.
Comm::Comm(MPI_Comm comm, std::source_location where) noexcept : view_(comm, where) {
    // Only owned communicators have their error handler changed.
    if (!is_null()) {
        check(MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN),
              "MPI_Comm_set_errhandler", where);
    }
}

/// @brief Releases ownership through the normal collective close path.
Comm::~Comm() noexcept {
    // Empty and moved-from objects do not call MPI.
    close();
}

/// @brief Transfers ownership without creating or freeing a communicator.
Comm::Comm(Comm&& other) noexcept : view_(std::exchange(other.view_, CommView{})) {
    // Existing views still refer to the same live MPI handle.
}

/// @brief Closes the destination and transfers ownership from the source.
Comm& Comm::operator=(Comm&& other) noexcept {
    if (this != &other) {
        // Closing a nonempty destination is collective.
        close();
        view_ = std::exchange(other.view_, CommView{});
    }
    return *this;
}

/// @brief Creates an owned duplicate of a live parent communicator.
Comm Comm::duplicate(CommView parent, std::source_location where) noexcept {
    // Check the lifetime boundary before entering the collective operation.
    require(!parent.is_null() && is_active(),"Duplicating a communicator requires a live parent and active MPI", where);

    MPI_Comm comm = MPI_COMM_NULL;
    check(MPI_Comm_dup(parent.native(), &comm), "MPI_Comm_dup", where);
    return Comm{comm, where};
}

/// @brief Creates a communicator for ranks with the same split color.
Comm Comm::split(
    CommView parent,
    int color,
    int key,
    std::source_location where) noexcept {
    // Every parent rank participates, including excluded ranks.
    require(!parent.is_null() && is_active(),"Splitting a communicator requires a live parent and active MPI", where);
    require(color >= 0 || color == MPI_UNDEFINED, "Split color must be nonnegative or MPI_UNDEFINED", where);

    MPI_Comm comm = MPI_COMM_NULL;
    check(MPI_Comm_split(parent.native(), color, key, &comm), "MPI_Comm_split", where);
    return Comm{comm, where};
}

/// @brief Takes responsibility for freeing a uniquely owned raw communicator.
Comm Comm::adopt(MPI_Comm& comm, std::source_location where) noexcept {
    // Predefined handles are borrowed and must never be freed by an owner.
    require(comm != MPI_COMM_WORLD && comm != MPI_COMM_SELF,"Predefined communicators cannot be adopted", where);

    Comm owner{comm, where};
    // Remove the raw source handle to make the ownership transfer explicit.
    comm = MPI_COMM_NULL;
    return owner;
}


/// @brief Frees a live owned communicator and clears cached metadata.
void Comm::close(std::source_location where) noexcept {
    if (is_null()) {
        return;
    }

    // Never call MPI_Comm_free after MPI_Finalize or during exception unwinding.
    require(is_active(),"An owned communicator must be closed before MPI_Finalize", where);
    require(std::uncaught_exceptions() == 0,"Cannot free an owned communicator during exception unwinding", where);

    MPI_Comm comm = view_.native();
    check(MPI_Comm_free(&comm), "MPI_Comm_free", where);
    view_ = CommView{};
}

/// @brief Releases the raw handle without freeing it.
MPI_Comm Comm::release() noexcept {
    // The caller now owns the handle; existing views remain borrowed from it.
    const MPI_Comm comm = view_.native();
    view_ = CommView{};
    return comm;
}

/// @brief Exchanges owners without any MPI communication.
void Comm::swap(Comm& other) noexcept {
    // Metadata and the handle move together.
    std::swap(view_, other.view_);
}

SharedMemoryRankOrder rank_order_by_shared_memory(CommView comm) {
    require(!comm.is_null() && is_active(), "Shared-memory rank ordering requires active MPI");
    require_main_thread();
    if (comm.size() == 1) return {{0}, 1};

    const auto size = static_cast<std::size_t>(comm.size());
    SharedMemoryRankOrder order{std::vector<int>(size), 0};
    std::vector<int> leaders(size);

    // The smallest parent rank identifies each shared-memory group.
    MPI_Comm handle = MPI_COMM_NULL;
    check(MPI_Comm_split_type(comm.native(), MPI_COMM_TYPE_SHARED,
              comm.rank(), MPI_INFO_NULL, &handle), "MPI_Comm_split_type(shared memory)");
    auto shared = Comm::adopt(handle);
    int leader = comm.rank();
    broadcast(shared.view(), leader, 0);
    shared.close();
    allgather(comm, std::span<const int>{&leader, 1}, std::span{leaders});

    std::iota(order.ranks.begin(), order.ranks.end(), 0);
    std::sort(order.ranks.begin(), order.ranks.end(), [&](int a, int b) {
        const int left = leaders[static_cast<std::size_t>(a)];
        const int right = leaders[static_cast<std::size_t>(b)];
        return left != right ? left < right : a < b;
    });
    for (int rank = 0; rank < comm.size(); ++rank)
        if (leaders[static_cast<std::size_t>(rank)] == rank) ++order.groups;
    return order;
}

} // namespace krona::mpi