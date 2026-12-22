#pragma once

#include <krona/linalg/trilinos/csr_pattern.hpp>
#include <krona/linalg/trilinos/vector.hpp>

#include <cstdint>
#include <span>
#include <utility>

namespace krona::linalg {
namespace detail {
// Each original input position maps to a distinct native CSR coefficient.
/// @brief Functor copying original-order CSR coefficients into finalized native slot order.
/// @tparam Input Readable 1D view indexed by original input slot.
/// @tparam Values Writable 1D native coefficient view.
/// @tparam Permutation Read-only 1D view mapping input slot to native entry slot.
template<class Input, class Values, class Permutation>
struct SetCsrValues {
    Input input;             ///< Source coefficients in original CSR input order.
    Values values;           ///< Destination native coefficient array.
    Permutation permutation; ///< Map from original input index to native slot.
    /// @brief Writes entry `i` from `input` into `values(permutation(i))` with scalar conversion.
    /// @param i Original CSR input position.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const
    { values(permutation(i)) = static_cast<typename Values::non_const_value_type>(input(i)); }
};
} // namespace detail

/// @brief Owns the coefficients of a Tpetra::CrsMatrix on a shared CSR graph.
/// @tparam Scalar Precision of each scalar coefficient.
/// @tparam Exec Kokkos execution space used by Tpetra and coefficient assembly.
/// @details Each finalized graph entry has one coefficient. Reassembling values leaves the graph in place.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class CsrMatrix {
public:
    using scalar_type = Scalar;
    using execution_space = Exec;
    using memory_space = typename Types<Scalar, Exec>::memory_space;
    using native_type = typename Types<Scalar, Exec>::matrix_type;
    template<class OtherScalar>
    using native_type_for = typename Types<OtherScalar, Exec>::matrix_type;
    static constexpr bool block_storage = false;

    /// @brief Collectively allocates coefficients and shares the pattern's graph and maps.
    explicit CsrMatrix(const CsrPattern<Exec>& pattern) : pattern_(pattern) {
        mpi::guarded([&] {
            matrix_ = create_native_structure<Scalar>();
            Kokkos::fence("Linalg: matrix initialization complete");
        });
    }
    CsrMatrix(const CsrMatrix&) = delete;
    CsrMatrix& operator=(const CsrMatrix&) = delete;
    ~CsrMatrix() { commit(); }

    /// @brief Returns the shared CSR sparsity pattern.
    /// @return Const reference to `pattern_`.
    [[nodiscard]] const CsrPattern<Exec>& pattern() const noexcept { return pattern_; }
    /// @brief Returns the owned row/unknown distribution.
    /// @return Const reference to the pattern's distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return pattern_.distribution(); }
    /// @brief Returns the block size (always `1` for scalar CSR storage).
    /// @return `1`.
    [[nodiscard]] static constexpr LocalOrdinal block_size() noexcept { return 1; }
    /// @brief Change counter used to decide whether preconditioning needs refreshing.
    /// @details Requesting a write view advances it immediately, even before kernels commit.
    /// @return Current modification revision.
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }

    /// @brief Allocates a native matrix of another precision on the same graph and maps.
    /// @tparam OtherScalar Precision of the new coefficients (for mixed-precision preconditioning).
    /// @return Finalized native `Tpetra::CrsMatrix` handle.
    template<class OtherScalar>
    [[nodiscard]] Teuchos::RCP<native_type_for<OtherScalar>> create_native_structure() const {
        auto matrix = Teuchos::rcp(new native_type_for<OtherScalar>(pattern_.native()));
        // Finalize the native operator on the existing graph. Row and vector maps are the same.
        matrix->fillComplete(distribution().native(), distribution().native());
        return matrix;
    }

    /// @brief Gets a writable view indexed by native CSR entry, preserving current values.
    /// @details Use `pattern().input_to_entry()` to map original CSR slots to native positions.
    /// @param exec Execution instance for this access batch.
    /// @return Flat mutable device view.
    [[nodiscard]] auto edit_values(const Exec& exec = {}) {
        begin_access(exec);
        ++revision_;
        return mpi::guarded([&] { return matrix_->getLocalValuesDevice(Tpetra::Access::ReadWrite); });
    }
    /// @brief Gets a write-only view for full coefficient overwrite (skips syncing old host values).
    /// @param exec Execution instance for this access batch.
    /// @return Flat mutable device view (uninitialized with respect to old host data).
    [[nodiscard]] auto overwrite_values(const Exec& exec = {}) {
        begin_access(exec);
        ++revision_;
        return mpi::guarded([&] { return matrix_->getLocalValuesDevice(Tpetra::Access::OverwriteAll); });
    }
    /// @brief Gets a read-only view indexed by native CSR entry on `exec`.
    /// @param exec Execution instance for this access batch.
    /// @return Flat read-only device view.
    [[nodiscard]] auto read_values(const Exec& exec = {}) const {
        begin_access(exec);
        return mpi::guarded([&] { return std::as_const(*matrix_).getLocalValuesDevice(Tpetra::Access::ReadOnly); });
    }
    /// @brief Fences the pending access batch's execution instance and clears the pending flag.
    /// @details Release access views before switching to host access or native Tpetra operations.
    void commit() const {
        if (pending_) { pending_exec_.fence("Linalg: matrix accesses committed"); pending_ = false; }
    }
    /// @brief Aborts if an access batch is still pending on this matrix.
    void require_committed() const
    { mpi::require(!pending_, "Linalg: matrix has pending reads or writes; call commit()"); }

    /// @brief Blocking host assembly in original CSR input order.
    /// @param input Host span containing `pattern().local_nonzeros()` coefficients in input order.
    void set_values(std::span<const Scalar> input) {
        require_committed();
        mpi::require(input.size() == pattern_.local_nonzeros(), "Linalg: wrong coefficient count");
        mpi::guarded([&] {
            auto values = matrix_->getLocalValuesHost(Tpetra::Access::OverwriteAll);
            auto permutation = pattern_.host_input_to_entry();
            for (std::size_t i = 0; i < input.size(); ++i) values(permutation[i]) = input[i];
            ++revision_;
        });
    }

    /// @brief Asynchronously copies coefficients from original CSR input order into native slots.
    /// @tparam Input Rank-1 Kokkos view accessible from `Exec`, of length `pattern().local_nonzeros()`.
    /// @param input Source coefficients in original CSR order.
    /// @param exec Execution instance on which to queue the copy (keep `input` alive until `commit()`).
    template<class Input>
    void set_values_async(Input input, const Exec& exec = {}) {
        static_assert(Input::rank == 1);
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Input::memory_space>::accessible);
        mpi::require(input.extent(0) == pattern_.local_nonzeros(), "Linalg: wrong coefficient count");
        auto values = overwrite_values(exec);
        auto permutation = pattern_.input_to_entry();
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for("linalg/set_csr_values", Policy(exec, 0, input.extent(0)),
            detail::SetCsrValues<Input, decltype(values), decltype(permutation)>{input, values, permutation});
    }

    /// @brief Collective, blocking `y = alpha * A * x + beta * y`, including remote imports.
    /// @param x Committed input vector sharing the matrix distribution (must not alias `y`).
    /// @param y Committed output vector sharing the matrix distribution.
    /// @param alpha Scale factor applied to `A * x`.
    /// @param beta Scale factor applied to existing entries of `y`.
    void apply(const Vector<Scalar, Exec>& x, Vector<Scalar, Exec>& y,
               Scalar alpha = Scalar{1}, Scalar beta = Scalar{0}) const {
        require_committed();
        x.require_committed();
        y.require_committed();
        // Use the exact map shared by the matrix, so local vector positions match its rows.
        const auto* map = distribution().native().getRawPtr();
        mpi::require(x.distribution().native().getRawPtr() == map && y.distribution().native().getRawPtr() == map,
                     "Linalg: vectors must share the matrix distribution");
        mpi::require(x.native().getRawPtr() != y.native().getRawPtr(), "Linalg: in-place matrix apply is unsupported");
        mpi::guarded([&] {
            matrix_->apply(*x.native(), *y.native(), Teuchos::NO_TRANS, alpha, beta);
            Kokkos::fence("Linalg: matrix apply complete");
        });
    }

    /// @brief Returns the underlying `Tpetra::CrsMatrix` handle for interoperability.
    /// @details Finish native edits before calling `mark_modified()` to trigger preconditioner refreshes.
    /// @return Const reference to the retained `RCP`.
    [[nodiscard]] const Teuchos::RCP<native_type>& native() const noexcept { return matrix_; }
    /// @brief Advances `revision()` after direct coefficient edits performed through `native()`.
    void mark_modified() { require_committed(); ++revision_; }

private:
    CsrPattern<Exec> pattern_;         ///< Shared CSR sparsity graph and entry maps.
    Teuchos::RCP<native_type> matrix_; ///< Owned native Tpetra CSR matrix.
    mutable Exec pending_exec_{};      ///< Execution instance of the active access batch.
    std::uint64_t revision_ = 0;       ///< Modification counter observed by `Preconditioner`.
    mutable bool pending_ = false;     ///< True while an uncommitted access batch is open.

    /// @brief Opens or joins the access batch on `exec`, rejecting instance switches before `commit()`.
    /// @param exec Execution instance requesting access.
    void begin_access(const Exec& exec) const {
        mpi::require(!pending_ || pending_exec_ == exec,
                     "Linalg: commit before switching execution instances");
        pending_exec_ = exec;
        pending_ = true;
    }
};

} // namespace krona::linalg
