#pragma once

#include <krona/linalg/amgx/detail/matrix.hpp>

namespace krona::linalg {

/// @brief AmgX matrix with one square dense row-major block per graph entry.
/// @tparam Scalar Coefficient precision (`float` or `double`).
/// @tparam Exec Kokkos execution space used for assembly buffers.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class BsrMatrix : public amgx::MatrixStorage<Scalar, Exec, BsrPattern<Exec>> {
public:
    /// @brief Allocates block coefficient storage on an existing `BsrPattern`.
    /// @param pattern Shared block-row CSR graph and expanded scalar distribution.
    explicit BsrMatrix(const BsrPattern<Exec>& pattern)
        : amgx::MatrixStorage<Scalar, Exec, BsrPattern<Exec>>(pattern) {}

    /// @brief Convenience constructor building a `BsrPattern` from `graph` and `block_size`.
    /// @param graph Block-row CSR graph.
    /// @param block_size Square block dimension `B` (equal on all ranks).
    BsrMatrix(const CsrPattern<Exec>& graph, LocalOrdinal block_size)
        : BsrMatrix(BsrPattern<Exec>(graph, block_size)) {}
};

} // namespace krona::linalg
