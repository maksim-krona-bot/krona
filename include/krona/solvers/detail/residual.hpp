#pragma once

#include <krona/execution/types.hpp>
#include <krona/mpi/collectives.hpp>

#include <cmath>
#include <cstddef>

namespace krona::solvers::detail {

/// @brief Reduction functor accumulating `sum(view(i)^2)` in `AccumulationReal`.
/// @tparam View Readable rank-one floating-point view.
template<class View>
struct SumSquaredKernel {
    View view;  ///< Source array over `[0, n)`.

    /// @brief Adds the squared entry `i` into `sum`.
    /// @param i Local index.
    /// @param sum Running sum of squares.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, AccumulationReal& sum) const {
        const AccumulationReal v = static_cast<AccumulationReal>(view(i));
        sum += v * v;
    }
};

/// @brief Measures the residual over the whole mesh. Each cell counts once.
/// @tparam Exec Execution space that assembled the residual.
/// @tparam View Rank-one view of the local residual.
/// @param exec Execution instance to read the view.
/// @param comm Communicator shared by all partitions.
/// @param view Local residual, with owned rows first.
/// @param owned Number of rows owned by this rank.
/// @param label Name shown in Kokkos profiles.
/// @return Euclidean norm over all owned rows on all ranks.
template<class Exec, class View>
AccumulationReal global_l2(const Exec& exec, mpi::CommView comm, View view, std::size_t owned, const char* label) {
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    AccumulationReal local = 0;
    if (owned > 0) Kokkos::parallel_reduce(label, Policy(exec, 0, owned), SumSquaredKernel<View>{view}, local);
    const auto global = mpi::allreduce<mpi::Reduction::sum>(comm, local);
    mpi::require(std::isfinite(global) && global >= AccumulationReal{0}, "Solver: nonfinite residual norm");
    return std::sqrt(global);
}

} // namespace krona::solvers::detail
