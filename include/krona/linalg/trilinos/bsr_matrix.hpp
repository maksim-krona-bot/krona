#pragma once

#include <krona/linalg/trilinos/bsr_pattern.hpp>
#include <krona/linalg/trilinos/vector.hpp>

#include <cstdint>
#include <span>
#include <utility>

namespace krona::linalg {
namespace detail {

/// @brief Wraps a flat native BSR buffer as an unmanaged `(entry, row, col)` view matching Tpetra's layout.
/// @tparam Native Native `Tpetra::BlockCrsMatrix` type providing `little_block_type::array_layout`.
/// @tparam Values Flat rank-1 Kokkos view of native block coefficients.
/// @param values Flat coefficient buffer.
/// @param blocks Number of local dense blocks.
/// @param size Square block dimension `B`.
/// @return Unmanaged rank-3 strided view indexed as `(native_entry, equation_row, unknown_col)`.
template<class Native, class Values>
auto block_values(Values values, std::size_t blocks, LocalOrdinal size) {
    // Adjacent graph entries hold adjacent dense blocks. Inside each block use Tpetra's
    // row and column strides so the view works with either native layout.
    using Layout = typename Native::little_block_type::array_layout;
    const std::size_t width = static_cast<std::size_t>(size);
    const std::size_t row_stride = std::is_same_v<Layout, Kokkos::LayoutLeft> ? 1 : width;
    const std::size_t col_stride = std::is_same_v<Layout, Kokkos::LayoutLeft> ? width : 1;
    using View = Kokkos::View<typename Values::value_type***, Kokkos::LayoutStride,
                              typename Values::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    return View(values.data(), Kokkos::LayoutStride(blocks, width*width,
                                                   width, row_stride, width, col_stride));
}

/// @brief Functor copying row-major input blocks into finalized native block slot order.
/// @tparam Input Rank-1 row-major or rank-3 `(entry, row, col)` readable view.
/// @tparam Blocks Writable rank-3 native block view.
/// @tparam Permutation Read-only rank-1 map from input block index to native block slot.
template<class Input, class Blocks, class Permutation>
struct SetBsrValues {
    Input input;             ///< Source coefficients in original block-graph order.
    Blocks blocks;           ///< Destination strided native block view.
    Permutation permutation; ///< Map from original block index to native block slot.
    std::size_t width;       ///< Square block dimension `B`.

    /// @brief Copies one scalar coefficient at flat row-major index `i`.
    /// @param i Flat index in `[0, blocks * B * B)`.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        // Decode a row-major input position, then let the destination view handle native strides.
        const auto entry = i/(width*width);
        const auto row = (i/width)%width;
        const auto column = i%width;
        using Value = typename Blocks::non_const_value_type;
        if constexpr (Input::rank == 1)
            blocks(permutation(entry), row, column) = static_cast<Value>(input(i));
        else blocks(permutation(entry), row, column) = static_cast<Value>(input(entry, row, column));
    }
};

} // namespace detail

/// @brief Owns the coefficients of a Tpetra::BlockCrsMatrix on a graph of block rows.
/// @tparam Scalar Precision of the values stored inside each dense block.
/// @tparam Exec Kokkos execution space used by Tpetra and coefficient assembly.
/// @details The graph indexes entire blocks. distribution() gives the scalar map used by vectors.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class BsrMatrix {
public:
    using scalar_type = Scalar;
    using execution_space = Exec;
    using memory_space = typename Types<Scalar, Exec>::memory_space;
    using native_type = typename Types<Scalar, Exec>::block_matrix_type;
    template<class OtherScalar>
    using native_type_for = typename Types<OtherScalar, Exec>::block_matrix_type;
    static constexpr bool block_storage = true;

    /// @brief Collectively allocates block coefficients using the pattern's graph and maps.
    explicit BsrMatrix(const BsrPattern<Exec>& pattern) : pattern_(pattern) {
        mpi::guarded([&] {
            matrix_ = create_native_structure<Scalar>();
            Kokkos::fence("Linalg: block matrix initialization complete");
        });
    }
    BsrMatrix(const CsrPattern<Exec>& graph, LocalOrdinal block_size)
        : BsrMatrix(BsrPattern<Exec>(graph, block_size)) {}
    BsrMatrix(const BsrMatrix&) = delete;
    BsrMatrix& operator=(const BsrMatrix&) = delete;
    ~BsrMatrix() { commit(); }

    /// @brief Returns the shared block-row CSR pattern and expanded scalar distribution.
    /// @return Const reference to `pattern_`.
    [[nodiscard]] const BsrPattern<Exec>& pattern() const noexcept { return pattern_; }
    /// @brief Returns the expanded scalar-DOF distribution used by vectors and solvers.
    /// @return Const reference to the scalar distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return pattern_.distribution(); }
    /// @brief Returns the square dense block dimension `B`.
    /// @return Block width/height `B`.
    [[nodiscard]] LocalOrdinal block_size() const noexcept { return pattern_.block_size(); }
    /// @brief Returns the total local scalar coefficient count (`blocks * B * B`).
    /// @return Number of scalar values stored locally.
    [[nodiscard]] std::size_t local_values() const noexcept
    { return pattern_.local_values(); }
    /// @brief Change counter observed by `Preconditioner` (advances when a write view is requested).
    /// @return Current modification revision.
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }

    /// @brief Allocates a native block matrix on the same logical graph and scalar maps.
    /// @tparam OtherScalar Precision of the new coefficients (for mixed-precision preconditioning).
    /// @return Newly allocated native `Tpetra::BlockCrsMatrix` handle.
    template<class OtherScalar>
    [[nodiscard]] Teuchos::RCP<native_type_for<OtherScalar>> create_native_structure() const {
        return Teuchos::rcp(new native_type_for<OtherScalar>(*pattern_.native(),
            *distribution().native(), *distribution().native(), block_size()));
    }

    /// @brief Gets a flat writable view in native order; prefer `edit_blocks()` for layout-independent code.
    /// @param exec Execution instance for this access batch.
    /// @return Flat mutable device view.
    [[nodiscard]] auto edit_values(const Exec& exec = {}) {
        begin_access(exec);
        ++revision_;
        return mpi::guarded([&] { return matrix_->getValuesDeviceNonConst(); });
    }
    /// @brief Gets a flat writable view for replacing all coefficients.
    /// @details Trilinos 17.2.1 uses `ReadWrite` internally, so old host values may still sync.
    /// @param exec Execution instance for this access batch.
    /// @return Flat mutable device view.
    [[nodiscard]] auto overwrite_values(const Exec& exec = {}) { return edit_values(exec); }
    /// @brief Gets a flat read-only view of native coefficients on `exec`.
    /// @param exec Execution instance for this access batch.
    /// @return Flat read-only device view.
    [[nodiscard]] auto read_values(const Exec& exec = {}) const {
        begin_access(exec);
        return mpi::guarded([&] { return std::as_const(*matrix_).getValuesDevice(); });
    }

    /// @brief Gets a writable view indexed as `(native_block, equation_row, unknown_col)`.
    /// @details Unmanaged alias into native storage; valid only during this access batch.
    /// @param exec Execution instance for this access batch.
    /// @return Strided rank-3 mutable device view.
    [[nodiscard]] auto edit_blocks(const Exec& exec = {})
    { return detail::block_values<native_type>(edit_values(exec), pattern_.local_nonzeros(), block_size()); }
    /// @brief Gets a writable view for full block replacement (may still sync old values in Trilinos 17.2.1).
    /// @param exec Execution instance for this access batch.
    /// @return Strided rank-3 mutable device view.
    [[nodiscard]] auto overwrite_blocks(const Exec& exec = {})
    { return detail::block_values<native_type>(overwrite_values(exec), pattern_.local_nonzeros(), block_size()); }
    /// @brief Gets a read-only view indexed as `(native_block, equation_row, unknown_col)`.
    /// @param exec Execution instance for this access batch.
    /// @return Strided rank-3 read-only device view.
    [[nodiscard]] auto read_blocks(const Exec& exec = {}) const
    { return detail::block_values<native_type>(read_values(exec), pattern_.local_nonzeros(), block_size()); }

    /// @brief Fences the pending access batch's execution instance and clears the pending flag.
    /// @details Release access views before switching to host access or native Tpetra operations.
    void commit() const {
        if (pending_) { pending_exec_.fence("Linalg: block matrix accesses committed"); pending_ = false; }
    }
    /// @brief Aborts if an access batch is still pending on this matrix.
    void require_committed() const
    { mpi::require(!pending_, "Linalg: matrix has pending reads or writes; call commit()"); }

    /// @brief Blocking host assembly: original block-graph order, row-major dense blocks.
    /// @param input Host span of length `local_values()`.
    void set_values(std::span<const Scalar> input) {
        require_committed();
        mpi::require(input.size() == local_values(), "Linalg: wrong BSR coefficient count");
        mpi::guarded([&] {
            auto raw = matrix_->getValuesHostNonConst();
            auto blocks = detail::block_values<native_type>(raw, pattern_.local_nonzeros(), block_size());
            const auto permutation = pattern_.host_input_to_entry();
            const auto width = static_cast<std::size_t>(block_size());
            for (std::size_t entry = 0; entry < permutation.size(); ++entry)
                for (std::size_t row = 0; row < width; ++row)
                    for (std::size_t column = 0; column < width; ++column)
                        blocks(permutation[entry], row, column) = input[(entry*width+row)*width+column];
            ++revision_;
        });
    }

    /// @brief Asynchronously copies blocks from original graph input order into native slots.
    /// @tparam Input Rank-1 flat row-major view or rank-3 `(input_entry, row, col)` view accessible from `Exec`.
    /// @param input Source block coefficients (keep alive until `commit()`).
    /// @param exec Execution instance on which to queue the copy.
    template<class Input>
    void set_values_async(Input input, const Exec& exec = {}) {
        static_assert(Input::rank == 1 || Input::rank == 3);
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Input::memory_space>::accessible);
        const auto width = static_cast<std::size_t>(block_size());
        if constexpr (Input::rank == 1)
            mpi::require(input.extent(0) == local_values(), "Linalg: wrong BSR coefficient count");
        else mpi::require(input.extent(0) == pattern_.local_nonzeros() &&
                          input.extent(1) == width && input.extent(2) == width,
                          "Linalg: wrong BSR block extents");
        const auto permutation = pattern_.input_to_entry();
        auto blocks = overwrite_blocks(exec);
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for("linalg/set_bsr_values", Policy(exec, 0, local_values()),
            detail::SetBsrValues<Input, decltype(blocks), decltype(permutation)>{input, blocks, permutation, width});
    }

    /// @brief Collective, blocking `y = alpha * A * x + beta * y`, including remote imports.
    /// @param x Committed input vector on the expanded scalar map (must not alias `y`).
    /// @param y Committed output vector on the expanded scalar map.
    /// @param alpha Scale factor applied to `A * x`.
    /// @param beta Scale factor applied to existing entries of `y`.
    void apply(const Vector<Scalar, Exec>& x, Vector<Scalar, Exec>& y,
               Scalar alpha = Scalar{1}, Scalar beta = Scalar{0}) const {
        require_committed();
        x.require_committed();
        y.require_committed();
        // Native apply consumes scalar DOFs. The block-row map is used only by the graph.
        const auto* map = distribution().native().getRawPtr();
        mpi::require(x.distribution().native().getRawPtr() == map && y.distribution().native().getRawPtr() == map,
                     "Linalg: vectors must share the matrix distribution");
        mpi::require(x.native().getRawPtr() != y.native().getRawPtr(), "Linalg: in-place matrix apply is unsupported");
        mpi::guarded([&] {
            matrix_->apply(*x.native(), *y.native(), Teuchos::NO_TRANS, alpha, beta);
            Kokkos::fence("Linalg: block matrix apply complete");
        });
    }

    /// @brief Returns the underlying `Tpetra::BlockCrsMatrix` handle for interoperability.
    /// @details Finish native edits before calling `mark_modified()` to trigger preconditioner refreshes.
    /// @return Const reference to the retained `RCP`.
    [[nodiscard]] const Teuchos::RCP<native_type>& native() const noexcept { return matrix_; }
    /// @brief Advances `revision()` after direct coefficient edits performed through `native()`.
    void mark_modified() { require_committed(); ++revision_; }

private:
    BsrPattern<Exec> pattern_;         ///< Shared block-row graph and expanded scalar distribution.
    Teuchos::RCP<native_type> matrix_; ///< Owned native Tpetra block CSR matrix.
    mutable Exec pending_exec_{};      ///< Execution instance of the active access batch.
    std::uint64_t revision_ = 0;       ///< Modification counter observed by `Preconditioner`.
    mutable bool pending_ = false;     ///< True while an uncommitted access batch is open.

    /// @brief Opens or joins the access batch on `exec`, rejecting instance switches before `commit()`.
    /// @param exec Execution instance requesting access.
    void begin_access(const Exec& exec) const {
        mpi::require(!pending_ || pending_exec_ == exec, "Linalg: commit before switching execution instances");
        pending_exec_ = exec;
        pending_ = true;
    }
};

} // namespace krona::linalg
