#pragma once

#include <krona/linalg/trilinos/distribution.hpp>
#include <krona/fields/transfer.hpp>

#include <utility>

namespace krona::linalg {

/// @brief Owns a Tpetra::Vector with one value for each locally owned unknown.
/// @tparam Scalar Precision of the stored values.
/// @tparam Exec Kokkos execution space used by Tpetra and the caller's kernels.
/// @details Tpetra imports remote values during matrix operations. The vector stores the owned values.
/// The local Kokkos view has shape (local_size(), 1) because Tpetra::Vector is a one-column multivector.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class Vector {
public:
    using scalar_type = Scalar;
    using execution_space = Exec;
    using memory_space = typename Types<Scalar, Exec>::memory_space;
    using native_type = typename Types<Scalar, Exec>::vector_type;
    
    /// @brief Allocates zero-initialized values and shares the distribution's native map.
    explicit Vector(const Distribution<Exec>& distribution) : distribution_(distribution) {
        mpi::guarded([&] {
            vector_ = Teuchos::rcp(new native_type(distribution_.native(), true));
        });
    }
    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;
    ~Vector() { commit(); }

    /// @brief Returns the number of locally owned scalar entries.
    /// @return Local vector length.
    [[nodiscard]] std::size_t local_size() const noexcept { return distribution_.local_size(); }
    /// @brief Returns the owned distribution backing this vector.
    /// @return Const reference to the distribution.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    /// @brief Gets writable device values, syncing existing values if Tpetra needs to.
    /// @details Submit kernels on `exec`, then call `commit()` before switching instances or passing to Tpetra.
    /// @param exec Execution instance for this access batch.
    /// @return Rank-2 Kokkos view of shape `(local_size(), 1)`.
    [[nodiscard]] auto edit(const Exec& exec = {}) {
        begin_access(exec);
        return mpi::guarded([&] { return vector_->getLocalViewDevice(Tpetra::Access::ReadWrite); });
    }
    /// @brief Gets a read-only device view and opens/joins the access batch on `exec`.
    /// @param exec Execution instance for this access batch.
    /// @return Rank-2 read-only Kokkos view of shape `(local_size(), 1)`.
    [[nodiscard]] auto read(const Exec& exec = {}) const {
        begin_access(exec);
        return mpi::guarded([&] { return std::as_const(*vector_).getLocalViewDevice(Tpetra::Access::ReadOnly); });
    }
    /// @brief Gets a write-only device view for full overwrite (skips syncing old host values).
    /// @param exec Execution instance for this access batch.
    /// @return Rank-2 Kokkos view of shape `(local_size(), 1)`.
    [[nodiscard]] auto overwrite(const Exec& exec = {}) {
        begin_access(exec);
        return mpi::guarded([&] { return vector_->getLocalViewDevice(Tpetra::Access::OverwriteAll); });
    }
    /// @brief Fences the pending access batch's execution instance and clears the pending flag.
    /// @details No-op if no batch is pending. Release access views before host or native calls.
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

    /// @brief Returns the underlying `Tpetra::Vector` handle for interoperability.
    /// @details Call `commit()` first; native operations bypass batch tracking.
    /// @return Const reference to the retained `RCP`.
    [[nodiscard]] const Teuchos::RCP<native_type>& native() const noexcept { return vector_; }
    

private:
    Distribution<Exec> distribution_;   ///< Shared owned distribution map.
    Teuchos::RCP<native_type> vector_;  ///< Owned native Tpetra vector.
    mutable Exec pending_exec_{};       ///< Execution instance of the active access batch.
    mutable bool pending_ = false;      ///< True while an uncommitted access batch is open.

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
