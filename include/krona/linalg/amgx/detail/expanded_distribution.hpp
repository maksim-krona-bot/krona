#pragma once

#include <krona/mpi/collectives.hpp>

#include <limits>

namespace krona::linalg {

/// @brief Expands each owned row ID into `components` consecutive scalar DOFs.
/// @tparam Exec Kokkos execution space associated with the distribution.
/// @param components Positive number of unknowns per row (must match across all ranks).
/// @return Expanded `Distribution` (shares `*this` when `components == 1`).
template<class Exec>
Distribution<Exec> Distribution<Exec>::expanded(LocalOrdinal components) const {
    return mpi::guarded([&] {
        mpi::require(components > 0, "Linalg: nonpositive component count");
        const auto min = mpi::allreduce<mpi::Reduction::min>(communicator(), components);
        const auto max = mpi::allreduce<mpi::Reduction::max>(communicator(), components);
        mpi::require(min == max, "Linalg: component count differs between ranks");
        if (components == 1) return *this;

        const auto width = static_cast<std::size_t>(components);
        const auto limit = static_cast<std::size_t>(std::numeric_limits<LocalOrdinal>::max());
        mpi::require(local_size() <= limit / width, "Linalg: expanded local count exceeds int range");
        std::vector<GlobalOrdinal> gids;
        gids.reserve(local_size() * width);
        for (const auto gid : data_->owned_gids()) {
            mpi::require(gid <= (std::numeric_limits<GlobalOrdinal>::max() - components) / components,
                         "Linalg: expanded GID overflows");
            for (LocalOrdinal c = 0; c < components; ++c)
                gids.push_back(gid * components + c);
        }
        return Distribution(gids, communicator());
    });
}

} // namespace krona::linalg
