#pragma once

#include <krona/linalg/amgx/bsr_pattern.hpp>
#include <krona/linalg/amgx/detail/system.hpp>
#include <krona/linalg/amgx/vector.hpp>
#include <krona/mpi/collectives.hpp>

#include <type_traits>

namespace krona::linalg {
template<class> class Solver;
}

namespace krona::linalg::amgx {

/// @brief Functor copying flat or `(entry, row, col)` input coefficients into assembly-order storage.
/// @tparam Input Rank-1 flat or rank-3 `(entry, row, col)` readable view.
/// @tparam Output Writable rank-1 device coefficient view.
template<class Input, class Output>
struct SetMatrixValues {
    Input input;       ///< Source coefficients in assembly order.
    Output output;     ///< Destination flat row-major coefficient view.
    std::size_t width; ///< Square block dimension (`1` for CSR, `B` for BSR).

    /// @brief Copies coefficient at flat index `i` with scalar conversion.
    /// @param i Flat entry index in `[0, entries * width * width)`.
    KOKKOS_INLINE_FUNCTION
    void operator()(std::size_t i) const {
        using Scalar = typename Output::non_const_value_type;
        if constexpr (Input::rank == 1) {
            output(i) = static_cast<Scalar>(input(i));
        } else {
            const auto entry = i / (width * width);
            const auto row = (i / width) % width;
            const auto column = i % width;
            output(i) = static_cast<Scalar>(input(entry, row, column));
        }
    }
};

/// @brief Shared CSR/BSR coefficient storage in assembly order with a lazily uploaded AmgX `System`.
/// @tparam Scalar Coefficient precision (`float` or `double`).
/// @tparam Exec Kokkos execution space used for assembly buffers.
/// @tparam Pattern `CsrPattern<Exec>` or `BsrPattern<Exec>`.
template<class Scalar, class Exec, class Pattern>
class MatrixStorage {
public:
    using scalar_type = Scalar;                                 ///< Stored coefficient precision.
    using execution_space = Exec;                               ///< Kokkos execution space.
    using memory_space = typename Exec::memory_space;           ///< Memory space backing `values_`.
    using values_type = Kokkos::View<Scalar*, memory_space>;    ///< Flat rank-1 coefficient view type.
    static constexpr bool block_storage = std::is_same_v<Pattern, BsrPattern<Exec>>; ///< True for BSR, false for CSR.

    static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);

    /// @brief Allocates coefficient storage matching `pattern.local_values()` (upload is deferred).
    /// @param pattern Shared CSR or BSR pattern.
    explicit MatrixStorage(const Pattern& pattern) : pattern_(pattern),
        values_(mpi::guarded([&] { return values_type("linalg/matrix_values", local_values()); })) {}
    /// @brief Matrices cannot be copied.
    MatrixStorage(const MatrixStorage&) = delete;
    /// @brief Matrices cannot be copy-assigned.
    MatrixStorage& operator=(const MatrixStorage&) = delete;
    /// @brief Commits any pending access batch before releasing storage.
    ~MatrixStorage() { commit(); }

    /// @brief Returns the shared CSR or BSR sparsity pattern.
    /// @return Const reference to `pattern_`.
    [[nodiscard]] const Pattern& pattern() const noexcept { return pattern_; }
    /// @brief Returns the owned scalar-DOF distribution used by vectors and solvers.
    /// @return Const reference to the distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return pattern_.distribution(); }
    /// @brief Modification counter observed during lazy coefficient synchronization.
    /// @return Current revision number.
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }

    /// @brief Returns the square block dimension (`1` for CSR, `B` for BSR).
    /// @return Block width/height.
    [[nodiscard]] LocalOrdinal block_size() const noexcept {
        if constexpr (block_storage) return pattern_.block_size();
        else return 1;
    }

    /// @brief Returns the total local scalar coefficient count.
    /// @return `local_nonzeros() * B * B` for BSR, `local_nonzeros()` for CSR.
    [[nodiscard]] std::size_t local_values() const noexcept {
        if constexpr (block_storage) return pattern_.local_values();
        else return pattern_.local_nonzeros();
    }

    /// @brief Gets a flat writable device view and advances `revision()`.
    /// @param exec Execution instance for this access batch.
    /// @return Flat mutable device view in assembly order.
    [[nodiscard]] auto edit_values(const Exec& exec = {}) {
        begin_access(exec);
        ++revision_;
        return values_;
    }
    /// @brief Gets a flat writable view for full replacement (same storage as `edit_values()` on AmgX).
    /// @param exec Execution instance for this access batch.
    /// @return Flat mutable device view.
    [[nodiscard]] auto overwrite_values(const Exec& exec = {}) { return edit_values(exec); }
    /// @brief Gets a flat read-only device view in the access batch on `exec`.
    /// @param exec Execution instance for this access batch.
    /// @return Flat read-only device view.
    [[nodiscard]] auto read_values(const Exec& exec = {}) const {
        begin_access(exec);
        return typename values_type::const_type(values_);
    }

    /// @brief Gets a writable row-major `(entry, row, col)` view (BSR only).
    /// @param exec Execution instance for this access batch.
    /// @return Unmanaged `LayoutRight` rank-3 mutable device view.
    [[nodiscard]] auto edit_blocks(const Exec& exec = {}) requires block_storage { return blocks(edit_values(exec)); }
    /// @brief Gets a writable row-major `(entry, row, col)` view for full replacement (BSR only).
    /// @param exec Execution instance for this access batch.
    /// @return Unmanaged `LayoutRight` rank-3 mutable device view.
    [[nodiscard]] auto overwrite_blocks(const Exec& exec = {}) requires block_storage { return edit_blocks(exec); }
    /// @brief Gets a read-only row-major `(entry, row, col)` view (BSR only).
    /// @param exec Execution instance for this access batch.
    /// @return Unmanaged `LayoutRight` rank-3 read-only device view.
    [[nodiscard]] auto read_blocks(const Exec& exec = {}) const requires block_storage { return blocks(read_values(exec)); }

    /// @brief Fences the pending access batch's execution instance and clears the pending flag.
    void commit() const {
        if (pending_) {
            mpi::guarded([&] { pending_exec_.fence("Linalg: matrix accesses committed"); });
            pending_ = false;
        }
    }
    /// @brief Aborts if an access batch is still pending on this matrix.
    void require_committed() const {
        mpi::require(!pending_, "Linalg: matrix has pending reads or writes; call commit()");
    }
    /// @brief Advances `revision()` after out-of-band edits so the next `sync()` re-uploads coefficients.
    void mark_modified() { require_committed(); ++revision_; }

    /// @brief Blocking host copy in original CSR order, with dense blocks in row-major order.
    /// @param input Host span of length `local_values()`.
    void set_values(std::span<const Scalar> input) {
        require_committed();
        require_input_mapping();
        mpi::require(input.size() == local_values(), "Linalg: wrong matrix coefficient count");
        using Host = Kokkos::View<const Scalar*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        mpi::guarded([&] { Kokkos::deep_copy(values_, Host(input.data(), input.size())); });
        ++revision_;
    }

    /// @brief Asynchronously copies coefficients from a device-accessible view into assembly-order storage.
    /// @tparam Input Rank-1 flat view (or rank-3 `(entry, row, col)` view for BSR).
    /// @param input Source coefficients (keep alive until `commit()`).
    /// @param exec Execution instance on which to queue the copy.
    template<class Input>
    void set_values_async(Input input, const Exec& exec = {}) {
        static_assert(Input::rank == 1 || (block_storage && Input::rank == 3));
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Input::memory_space>::accessible);
        require_input_mapping();
        const auto width = static_cast<std::size_t>(block_size());
        const auto entries = graph().local_nonzeros();
        if constexpr (Input::rank == 1)
            mpi::require(input.extent(0) == local_values(), "Linalg: wrong matrix coefficient count");
        else
            mpi::require(input.extent(0) == entries && input.extent(1) == width && input.extent(2) == width,
                         "Linalg: wrong BSR block extents");
        const auto values = overwrite_values(exec);
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for("linalg/set_values", Policy(exec, 0, local_values()),
            SetMatrixValues<Input, values_type>{input, values, width});
    }

    /// @brief Collectively computes `y = alpha * A * x + beta * y`, including remote columns.
    /// @param x Committed input vector sharing the matrix distribution (must not alias `y`).
    /// @param y Committed output vector sharing the matrix distribution.
    /// @param alpha Scale factor applied to `A * x`.
    /// @param beta Scale factor applied to existing entries of `y`.
    void apply(const Vector<Scalar, Exec>& x, Vector<Scalar, Exec>& y,
               Scalar alpha = Scalar{1}, Scalar beta = Scalar{0}) const {
        check_vectors(x, y);
        auto& system = sync();
        if (distribution().local_size() == 0) return;
        if (alpha == Scalar{1} && beta == Scalar{0}) {
            system.multiply(x.data(), y.data());
            return;
        }

        mpi::guarded([&] {
            using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
            if (product_.extent(0) != y.local_size())
                product_ = values_type(Kokkos::view_alloc(Kokkos::WithoutInitializing, "linalg/apply"), y.local_size());
            const auto product = product_;
            auto* const output = y.data();
            system.multiply(x.data(), product.data());
            const Exec exec{};
            Kokkos::parallel_for("linalg/apply_scale", Policy(exec, 0, y.local_size()), KOKKOS_LAMBDA(std::size_t i) {
                output[i] = beta == Scalar{0} ? alpha * product(i) : alpha * product(i) + beta * output[i];
            });
            exec.fence("Linalg: apply complete");
        });
    }

private:
    template<class> friend class ::krona::linalg::Solver;

    /// @brief Verifies matrix and vector commitment, shared distribution, and non-aliasing.
    /// @param x Input vector.
    /// @param y Output vector.
    void check_vectors(const Vector<Scalar, Exec>& x, const Vector<Scalar, Exec>& y) const {
        require_committed();
        x.require_committed();
        y.require_committed();
        mpi::require(distribution().shares_map(x.distribution()) && distribution().shares_map(y.distribution()),
                     "Linalg: vectors must share the matrix distribution");
        mpi::require(&x != &y, "Linalg: input and output vectors alias");
    }

    /// @brief Returns the underlying CSR graph for either CSR or BSR patterns.
    /// @return Const reference to `CsrPattern<Exec>`.
    const CsrPattern<Exec>& graph() const noexcept {
        if constexpr (block_storage) return pattern_.block_graph();
        else return pattern_;
    }

    /// @brief Aborts if `pattern_` was built with `keep_input_mapping = false`.
    void require_input_mapping() const {
        mpi::require(pattern_.has_input_mapping(), "Linalg: original CSR input mapping was disabled");
    }

    /// @brief Wraps a flat buffer as an unmanaged row-major `(entry, row, col)` view.
    /// @tparam Values Flat rank-1 view type.
    /// @param values Flat coefficient buffer.
    /// @return Unmanaged `LayoutRight` rank-3 view.
    template<class Values>
    auto blocks(Values values) const {
        const auto width = static_cast<std::size_t>(block_size());
        using BlockView = Kokkos::View<typename Values::value_type***, Kokkos::LayoutRight, memory_space,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        return BlockView(values.data(), graph().local_nonzeros(), width, width);
    }

    /// @brief Opens or joins the access batch on `exec`, rejecting instance switches before `commit()`.
    /// @param exec Execution instance requesting access.
    void begin_access(const Exec& exec) const {
        mpi::require(!pending_ || pending_exec_ == exec, "Linalg: commit before switching execution instances");
        pending_exec_ = exec;
        pending_ = true;
    }

    /// @brief Collectively uploads the graph on first use or replaces coefficients if any rank changed.
    /// @return Reference to the synchronized AmgX `System`.
    System& sync() const {
        require_committed();
        if (!system_) {
            const auto& csr = graph();
            const auto& rows = csr.distribution();
            system_ = mpi::guarded([&] {
                return std::make_unique<System>(rows.communicator(), std::is_same_v<Scalar, float>,
                    static_cast<int>(rows.global_size()), static_cast<int>(rows.local_size()), block_size(),
                    csr.row_offsets(), csr.dense_columns(), csr.partition_offsets(), values_.data());
            });
        } else if (mpi::allreduce<mpi::Reduction::max>(distribution().communicator(),
                       static_cast<int>(uploaded_revision_ != revision_))) {
            system_->replace_coefficients(values_.data());
        } else {
            return *system_;
        }
        uploaded_revision_ = revision_;
        ++generation_;
        return *system_;
    }

    Pattern pattern_;                      ///< Shared CSR or BSR sparsity pattern.
    values_type values_;                   ///< Flat assembly-order coefficients on device.
    mutable values_type product_;          ///< Cached scratch buffer for `alpha*A*x + beta*y`.
    mutable std::unique_ptr<System> system_; ///< Lazily uploaded AmgX system.
    mutable std::uint64_t generation_ = 0; ///< Count of uploads/coefficient replacements seen by `Solver`.
    mutable std::uint64_t uploaded_revision_ = 0; ///< Matrix revision last pushed to `system_`.
    std::uint64_t revision_ = 0;           ///< Current local modification revision.
    mutable Exec pending_exec_{};          ///< Execution instance of the active access batch.
    mutable bool pending_ = false;         ///< True while an uncommitted access batch is open.
};

} // namespace krona::linalg::amgx