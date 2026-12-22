#pragma once

#include <krona/linalg/amgx/detail/matrix.hpp>

namespace krona::linalg {

/// @brief AmgX matrix with one scalar coefficient per graph entry.
/// @tparam Scalar Coefficient precision (`float` or `double`).
/// @tparam Exec Kokkos execution space used for assembly buffers.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class CsrMatrix : public amgx::MatrixStorage<Scalar, Exec, CsrPattern<Exec>> {
public:
    /// @brief Allocates scalar coefficient storage on an existing `CsrPattern`.
    /// @param pattern Shared CSR graph and row distribution.
    explicit CsrMatrix(const CsrPattern<Exec>& pattern)
        : amgx::MatrixStorage<Scalar, Exec, CsrPattern<Exec>>(pattern) {}
};

} // namespace krona::linalg
