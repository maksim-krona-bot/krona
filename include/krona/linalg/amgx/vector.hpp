#pragma once

#include <krona/linalg/amgx/distribution.hpp>
#include <krona/fields/transfer.hpp>


namespace krona::linalg {

namespace amgx {
template<class, class, class> class MatrixStorage;
}

/// @brief Owns the locally assembled vector values in component order (one column).
/// @tparam Scalar Value precision (`float` or `double`).
/// @tparam Exec Kokkos execution space used for assembly and transfers.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class Vector {
public:
    using scalar_type = Scalar;                                             ///< Stored value precision.
    using execution_space = Exec;                                           ///< Kokkos execution space.
    using memory_space = typename Exec::memory_space;                       ///< Memory space backing `values_`.
    using view_type = Kokkos::View<Scalar**, Kokkos::LayoutLeft, memory_space>; ///< Native rank-2 view shape `(local_size(), 1)`.
    
    /// @brief Allocates zero-initialized storage for the locally owned unknowns.
    /// @param distribution Owned row/unknown distribution.
    explicit Vector(const Distribution<Exec>& distribution) : distribution_(distribution),
        values_(mpi::guarded([&] { return view_type("linalg/vector", distribution.local_size(), 1); })) {}
    /// @brief Vectors cannot be copied.
    Vector(const Vector&) = delete;
    /// @brief Vectors cannot be copy-assigned.
    Vector& operator=(const Vector&) = delete;
    /// @brief Commits any pending access batch before releasing storage.
    ~Vector() { commit(); }

    /// @brief Returns the number of locally owned scalar entries.
    /// @return Local vector length.
    [[nodiscard]] std::size_t local_size() const noexcept { return distribution_.local_size(); }
    /// @brief Returns the owned distribution backing this vector.
    /// @return Const reference to the distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    /// @brief Gets writable device values and opens/joins the access batch on `exec`.
    /// @details Submit kernels on `exec`, then call `commit()` before switching instances or solving.
    /// @param exec Execution instance for this access batch.
    /// @return Rank-2 Kokkos view of shape `(local_size(), 1)`.
    [[nodiscard]] auto edit(const Exec& exec = {}) {
        begin_access(exec);
        return values_;
    }
    /// @brief Gets a read-only device view and opens/joins the access batch on `exec`.
    /// @param exec Execution instance for this access batch.
    /// @return Rank-2 read-only Kokkos view of shape `(local_size(), 1)`.
    [[nodiscard]] auto read(const Exec& exec = {}) const {
        begin_access(exec);
        return typename view_type::const_type(values_);
    }
    /// @brief Gets a writable view for full overwrite (same storage as `edit()` on AmgX).
    /// @param exec Execution instance for this access batch.
    /// @return Rank-2 Kokkos view of shape `(local_size(), 1)`.
    [[nodiscard]] auto overwrite(const Exec& exec = {}) {
        return edit(exec);
    }
    /// @brief Fences the pending access batch's execution instance and clears the pending flag.
    void commit() const {
        if (pending_) { mpi::guarded([&] { pending_exec_.fence("Linalg: vector accesses committed"); }); pending_ = false; }
    }
    /// @brief Aborts if an access batch is still pending on this vector.
    void require_committed() const
    { mpi::require(!pending_, "Linalg: vector has pending reads or writes; call commit()"); }

    /// @brief Asynchronously fills all locally owned entries with `value`.
    /// @param value Scalar fill value.
    /// @param exec Execution instance on which to queue the fill.
    void fill_async(Scalar value, const Exec& exec = {})
    { mpi::guarded([&] { Kokkos::deep_copy(exec, overwrite(exec), value); }); }

    /// @brief Fills all locally owned entries with `value` and commits the batch on `exec`.
    /// @param value Scalar fill value.
    /// @param exec Execution instance on which to run and fence the fill.
    void fill(Scalar value, const Exec& exec = {})
    { fill_async(value, exec); commit(); }

    /// @brief Asynchronously copies the owned prefix of a rank-1 component view into this vector.
    /// @tparam Component Readable rank-1 Kokkos view (component strides are respected).
    /// @param component Source component view.
    /// @param exec Execution instance on which to queue the copy.
    template<class Component>
    void copy_from_component_async(Component component, const Exec& exec = {}) {
        static_assert(Kokkos::is_view<Component>::value && Component::rank == 1,
                      "Linalg: a component must be a rank-one Kokkos view");
        const auto target = overwrite(exec);
        fields::copy_to_dofs_async(exec, component, Kokkos::subview(target, Kokkos::ALL(), 0));
    }

    /// @brief Asynchronously copies this vector into a rank-1 component's owned prefix (tails untouched).
    /// @tparam Component Writable rank-1 Kokkos view (component strides are respected).
    /// @param component Destination component view.
    /// @param exec Execution instance on which to queue the copy.
    template<class Component>
    void copy_to_component_async(Component component, const Exec& exec = {}) const {
        static_assert(Kokkos::is_view<Component>::value && Component::rank == 1,
                      "Linalg: a component must be a rank-one Kokkos view");
        const auto source = read(exec);
        fields::copy_from_dofs_async(exec, Kokkos::subview(source, Kokkos::ALL(), 0), component);
    }

    /// @brief Blocking counterpart to `copy_from_component_async()`: copies and commits `exec`.
    /// @tparam Component Readable rank-1 Kokkos view.
    /// @param component Source component view.
    /// @param exec Execution instance on which to run and fence the copy.
    template<class Component>
    void copy_from_component(Component component, const Exec& exec = {})
    { copy_from_component_async(component, exec); commit(); }

    /// @brief Blocking counterpart to `copy_to_component_async()`: copies and commits `exec`.
    /// @tparam Component Writable rank-1 Kokkos view.
    /// @param component Destination component view.
    /// @param exec Execution instance on which to run and fence the copy.
    template<class Component>
    void copy_to_component(Component component, const Exec& exec = {}) const
    { copy_to_component_async(component, exec); commit(); }

private:
    template<class, class, class> friend class amgx::MatrixStorage;
    template<class> friend class Solver;

    /// @brief Returns raw mutable device pointer for AmgX upload/download.
    /// @return Pointer to owned values.
    Scalar* data() noexcept { return values_.data(); }
    /// @brief Returns raw read-only device pointer for AmgX upload.
    /// @return Pointer to owned values.
    const Scalar* data() const noexcept { return values_.data(); }

    Distribution<Exec> distribution_; ///< Shared owned distribution.
    view_type values_;                ///< Device storage of shape `(local_size(), 1)`.
    mutable Exec pending_exec_{};     ///< Execution instance of the active access batch.
    mutable bool pending_ = false;    ///< True while an uncommitted access batch is open.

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
