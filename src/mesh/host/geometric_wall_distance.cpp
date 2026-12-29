#include "detail/wall_tree.hpp"

#include <krona/mpi/collectives.hpp>

#include <algorithm>
#include <numeric>

namespace krona::mesh::host::wall_detail {
namespace {

using Rank = decltype(MeshPart::rank);
constexpr std::size_t capacity = 4096; ///< Maximum number of cell queries per direction in one exchange.

/// @brief Shares six coordinates per rank, including the inverted bounds of empty ranks.
/// @param comm Mesh communicator.
/// @param local Bounds contributed by this rank.
/// @return Axis-aligned boxes in rank order.
[[nodiscard]] std::vector<Box> gather_boxes(mpi::CommView comm, const Box& local) {
    const std::array<Real, 6> send{local.low[0], local.low[1], local.low[2],
                                   local.high[0], local.high[1], local.high[2]};
    std::vector<Real> receive(send.size() * static_cast<std::size_t>(comm.size()));
    mpi::allgather(comm, std::span{send}, std::span{receive});
    std::vector<Box> boxes(static_cast<std::size_t>(comm.size()));
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto* data = receive.data() + i * send.size();
        boxes[i] = {{data[0], data[1], data[2]}, {data[3], data[4], data[5]}};
    }
    return boxes;
}

/// @brief Tests whether any cell search region could reach a rank's walls.
/// @param a Union bounds of cell search regions.
/// @param b Bounds of the remote wall vertices.
/// @return False for empty or disjoint boxes.
[[nodiscard]] bool overlaps(const Box& a, const Box& b) noexcept {
    if (a.empty() || b.empty()) return false;
    for (std::size_t i = 0; i < 3; ++i)
        if (a.high[i] < b.low[i] || b.high[i] < a.low[i]) return false;
    return true;
}

/// @brief Bounds the distance to a nonempty surface by the farthest corner of its box.
/// @param p Cell centre.
/// @param box Nonempty wall bounds.
/// @return Radius guaranteed to reach at least one point of the surface.
[[nodiscard]] Real radius(const Vector& p, const Box& box) noexcept {
    Vector delta{};
    for (std::size_t i = 0; i < 3; ++i)
        delta[i] = std::max(std::abs(p[i] - box.low[i]), std::abs(p[i] - box.high[i]));
    return std::nextafter(aux_detail::length(delta), infinity);
}

/// @brief Selects a nearby nonempty wall box to bound queries on ranks without local walls.
/// @param mesh Local cell centres.
/// @param walls Global list containing at least one nonempty box.
/// @return Box minimizing the far-corner bound at the local partition centre.
[[nodiscard]] Box seed_box(const MeshPart& mesh, std::span<const Box> walls) {
    Box cells;
    for (std::size_t i = 0; i < static_cast<std::size_t>(mesh.n_own); ++i)
        cells.include(aux_detail::cell_center(mesh, i));
    if (cells.empty()) return {};
    Vector centre{};
    for (std::size_t i = 0; i < 3; ++i) centre[i] = std::midpoint(cells.low[i], cells.high[i]);
    Box seed;
    Real best = infinity;
    for (const auto& box : walls) {
        if (box.empty()) continue;
        const auto bound = radius(centre, box);
        if (bound < best) {
            best = bound;
            seed = box;
        }
    }
    return seed;
}

/// @brief Returns a conservative pruning radius even when the stored distance rounded down.
/// @param p Owned cell centre.
/// @param distance Closest measured distance so far, infinity before the first answer.
/// @param seed A nonempty rank box supplying an initial upper bound.
/// @return Radius used only for pruning. Only measured distances enter the output.
[[nodiscard]] Real search_radius(const Vector& p, GeometryReal distance, const Box& seed) noexcept {
    if (!std::isfinite(distance)) return radius(p, seed);
    return std::nextafter(distance, std::numeric_limits<GeometryReal>::infinity());
}

/// @brief Keeps the closest representable result, allowing closer peers to replace an overflow.
/// @param distance Stored minimum, initially infinity.
/// @param candidate Measured distance to a local or remote wall.
void update(GeometryReal& distance, Real candidate) noexcept {
    if (candidate < distance && candidate <= std::numeric_limits<GeometryReal>::max())
        distance = static_cast<GeometryReal>(candidate);
}

/// @brief Reuses flat MPI buffers across all peers, independent of the number of owned cells.
struct Batch {
    std::vector<Real> outgoing = std::vector<Real>(3 * capacity);      ///< Packed query coordinates.
    std::vector<Real> incoming = std::vector<Real>(3 * capacity);      ///< Remote query coordinates.
    std::vector<Real> answers = std::vector<Real>(capacity);           ///< Distances computed here.
    std::vector<Real> results = std::vector<Real>(capacity);           ///< Distances returned by the peer.
    std::vector<std::size_t> ids = std::vector<std::size_t>(capacity); ///< Owned cells in send order.
};

/// @brief Exchanges bounded batches with one peer until both query streams end.
/// @param comm Isolated mesh communicator.
/// @param peer Rank paired with this rank for the current round.
/// @param mesh Local cell geometry.
/// @param tree Local wall index, possibly empty.
/// @param remote Wall bounds on the peer.
/// @param seed Nonempty wall box for initial pruning.
/// @param count Owned prefix to scan, zero when this rank only answers queries.
/// @param best Measured minima in owned cell order.
/// @param batch Reusable message storage.
void query_peer(mpi::CommView comm, Rank peer, const MeshPart& mesh, const WallTree& tree,
                const Box& remote, const Box& seed, std::size_t count, std::span<GeometryReal> best, Batch& batch) {
    const auto type = mpi::datatype<Real>();
    std::size_t cell = 0;
    for (;;) {
        std::size_t sent = 0;
        while (cell < count && sent < capacity) {
            const auto i = cell++;
            const auto p = aux_detail::cell_center(mesh, i);
            const auto limit = search_radius(p, best[i], seed);
            if (remote.distance_squared(p) > limit * limit) continue;
            batch.ids[sent] = i;
            std::copy(p.begin(), p.end(), batch.outgoing.data() + 3 * sent);
            ++sent;
        }
        MPI_Status status{};
        mpi::check(MPI_Sendrecv(batch.outgoing.data(), static_cast<Rank>(3 * sent), type, peer, 1,
                                batch.incoming.data(), static_cast<Rank>(3 * capacity), type, peer, 1,
                                comm.native(), &status), "MPI_Sendrecv(wall queries)");
        Rank elements{};
        mpi::check(MPI_Get_count(&status, type, &elements), "MPI_Get_count(wall queries)");
        const auto received = static_cast<std::size_t>(elements) / 3;
        for (std::size_t j = 0; j < received; ++j) {
            const auto* p = batch.incoming.data() + 3 * j;
            batch.answers[j] = tree.nearest({p[0], p[1], p[2]});
        }
        if (sent + received != 0) {
            mpi::check(MPI_Sendrecv(batch.answers.data(), static_cast<Rank>(received), type, peer, 2,
                                    batch.results.data(), static_cast<Rank>(sent), type, peer, 2,
                                    comm.native(), MPI_STATUS_IGNORE), "MPI_Sendrecv(wall distances)");
            for (std::size_t j = 0; j < sent; ++j)
                update(best[batch.ids[j]], batch.results[j]);
        }
        // A full batch may have more queries. Both partners see the same two counts.
        if (sent < capacity && received < capacity) return;
    }
}

} // namespace

void geometric_distance(const MeshPart& mesh, mpi::CommView comm, std::span<const std::uint8_t> mask,
                        std::span<GeometryReal> distance) {
    const WallTree tree(mesh, mask);
    const auto local = tree.bounds();
    const auto walls = gather_boxes(comm, local);
    if (std::all_of(walls.begin(), walls.end(), [](const Box& b) { return b.empty(); })) return;

    const auto count = static_cast<std::size_t>(mesh.n_own);
    const auto seed = local.empty() ? seed_box(mesh, walls) : local;
    Box region;
    for (std::size_t i = 0; i < count; ++i) {
        const auto p = aux_detail::cell_center(mesh, i);
        if (!local.empty()) update(distance[i], tree.nearest(p));
        if (comm.size() > 1) region.include(p, search_radius(p, distance[i], seed));
    }
    if (comm.size() > 1) {
        const auto regions = gather_boxes(comm, region);
        Batch batch;
        // Pair ranks whose sum modulo the communicator size equals the round.
        // Both partners can skip a round using identical, immutable bounds.
        for (Rank round = 0; round < comm.size(); ++round) {
            Rank peer = round - comm.rank();
            if (peer < 0) peer += comm.size();
            if (peer == comm.rank()) continue;
            const auto j = static_cast<std::size_t>(peer);
            const bool send = overlaps(region, walls[j]);
            if (send || overlaps(regions[j], local))
                query_peer(comm, peer, mesh, tree, walls[j], seed, send ? count : 0, distance, batch);
        }
    }
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(distance[i])) mpi::fatal("Geometric wall distance exceeds GeometryReal");
}

} // namespace krona::mesh::host::wall_detail
