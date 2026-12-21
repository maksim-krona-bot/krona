#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/transport/transient/detail/kernels.hpp>
#include <krona/transport/transient/detail/validation.hpp>

#include <array>
#include <optional>

namespace krona::transport::transient {

/// @brief Rotates one or two accepted owned-cell fields for backward Euler or BDF2.
/// Submit copies and consumers on the same execution instance. Keep source fields and
/// the history alive until their queued operations complete.
/// @tparam Scalar Storage type of every field component.
/// @tparam Exec Execution space used for the history.
/// @tparam MassScalar Storage type of a time-dependent multiplier, or void for a shared multiplier.
/// @tparam Components Number of stored field components.
template<class Scalar, class Exec = execution::ExecutionSpace, class MassScalar = void, int Components = 1>
class AcceptedHistory {
    static_assert(std::is_floating_point_v<Scalar> && Components > 0);
    static constexpr bool stores_mass = !std::is_void_v<MassScalar>;            ///< Whether each layer saves a multiplier.
    static_assert(!stores_mass || std::is_floating_point_v<MassScalar>);

    using Space = typename Exec::memory_space;                                  ///< Memory space of history snapshots.
    using FieldStorage = fields::FieldStorage<Scalar, Components, Exec>;        ///< Field storage of one accepted layer.
    using MassValue = std::conditional_t<stores_mass, MassScalar, ComputeReal>; ///< Multiplier storage type when enabled.
    using MassView = Kokkos::View<MassValue*, Space>;                           ///< Writable multiplier snapshot.
    using ConstMassView = Kokkos::View<const MassValue*, Space>;                ///< Read-only multiplier descriptor for assembly.
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;   ///< Owned-cell copy policy.

public:
    /// @brief Allocates one owned buffer for backward Euler or two for BDF2.
    /// @param owned Number of owned cells saved in each buffer.
    /// @param exec Execution instance used by the copies and their consumers.
    /// @param layers Maximum number of accepted time levels to retain, one or two.
    explicit AcceptedHistory(std::size_t owned, Exec exec = {}, std::size_t layers = 2)
        : exec_(exec), owned_(owned), capacity_(layers) {
        mpi::require(layers == 1 || layers == 2, "Transient: history capacity must be one or two");
        execution::require_kokkos();
        mpi::guarded([&] {
            for (std::size_t slot = 0; slot < layers; ++slot) {
                fields_[slot].emplace("transient/accepted_field", owned_, fields::FieldLocation::OwnCell, exec_);
                if constexpr (stores_mass)
                    masses_[slot] = MassView(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing,
                                                              "transient/accepted_mass"), owned_);
            }
        });
    }

    AcceptedHistory(const AcceptedHistory&) = delete;
    AcceptedHistory& operator=(const AcceptedHistory&) = delete;

    /// @brief Returns how many accepted layers are available.
    /// @return Number of stored levels (0 up to the configured capacity).
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    /// @brief Copies owned values of an accepted step. All levels share the same multiplier.
    /// @tparam Field Readable scalar or multicomponent field descriptor.
    /// @param field Accepted field with at least the owned prefix, in history storage precision.
    template<class Field> requires (!stores_mass)
    void accept_step_async(Field field) {
        const auto slot = next_slot();
        mpi::guarded([&] { copy_field(slot, fields::pack(field)); });
        publish(slot);
    }

    /// @brief Copies owned values and the multiplier from the same accepted step.
    /// @tparam Field Readable scalar or multicomponent field descriptor.
    /// @tparam MassField Rank-one view of the multiplier in MassScalar precision.
    /// @param field Accepted field with at least the owned prefix, in history storage precision.
    /// @param mass Integrated mass or volume for the same accepted cells and time.
    template<class Field, class MassField> requires (stores_mass)
    void accept_step_async(Field field, MassField mass) {
        detail::validate_view<Exec>(mass, owned_);
        static_assert(std::is_same_v<MassScalar, typename MassField::non_const_value_type>,
                      "Transient: snapshot source and history multiplier types must match");
        const auto slot = next_slot();
        mpi::guarded([&] {
            copy_field(slot, fields::pack(field));
            copy_owned(masses_[slot], mass);
        });
        publish(slot);
    }

    /// @brief Returns accepted levels newest first with a shared, time-independent multiplier.
    /// @tparam Layers Number of accepted layers requested, one or two.
    /// @tparam Mass Device-callable provider of the shared multiplier.
    /// @param mass One time-independent multiplier provider for all requested levels.
    /// @return Borrowed descriptors valid until their slots are reused.
    template<std::size_t Layers, class Mass> requires (!stores_mass)
    [[nodiscard]] auto history(const Mass& mass) const {
        return build_history<Layers>([&](std::size_t slot) {
            return TimeLevel{mass, fields_[slot]->view()};
        });
    }

    /// @brief Returns accepted levels newest first with their saved multipliers.
    /// @tparam Layers Number of accepted layers requested, one or two.
    /// @return Borrowed descriptors valid until their slots are reused.
    template<std::size_t Layers> requires (stores_mass)
    [[nodiscard]] auto history() const {
        return build_history<Layers>([&](std::size_t slot) {
            return TimeLevel{CellMass{ConstMassView{masses_[slot]}}, fields_[slot]->view()};
        });
    }

private:
    Exec exec_;                                            ///< Instance ordering copies and assembly.
    std::size_t owned_;                                    ///< Number of owned cells per snapshot.
    std::size_t capacity_;                                 ///< Configured number of allocated slots.
    std::array<std::optional<FieldStorage>, 2> fields_;    ///< Owned fields in the allocated slots.
    std::array<MassView, stores_mass ? 2 : 0> masses_;     ///< Optional saved multiplier per field.
    std::size_t latest_ = 0;                               ///< Slot of the newest accepted level when size_ is nonzero.
    std::size_t size_ = 0;                                 ///< Number of accepted levels, capped at capacity_.

    /// @brief Queues a copy of the owned components into a history slot.
    /// @tparam Pack Readable component pack matching field storage precision and width.
    /// @param slot Destination slot index.
    /// @param source Field supplying the owned prefix.
    template<class Pack>
    void copy_field(std::size_t slot, Pack source) {
        static_assert(Pack::homogeneous && std::is_same_v<Scalar, std::remove_const_t<typename Pack::value_type>>,
                      "Transient: snapshot source and history field types must match");
        transport::detail::validate_pack<Exec, Components, false>(source, owned_);
        if constexpr (Components == 1) {
            copy_owned(fields_[slot]->view().kokkos_view(), source.template component<0>());
        } else if (owned_ != 0) {
            auto destination = fields::pack(fields_[slot]->view());
            Kokkos::parallel_for("transient/accept_field", Policy(exec_, 0, owned_),
                detail::CopyOwnedRows<decltype(destination), Pack>{destination, source});
        }
    }

    /// @brief Copies the owned prefix of one scalar field or multiplier view.
    /// @tparam Destination Writable rank-one view of the history buffer.
    /// @tparam Source Readable rank-one view with at least the owned prefix.
    /// @param destination History buffer to fill.
    /// @param source Scalar value or multiplier to snapshot.
    template<class Destination, class Source>
    void copy_owned(const Destination& destination, const Source& source) const {
        if (owned_ != 0) {
            const auto prefix = Kokkos::subview(source, std::pair<std::size_t, std::size_t>{0, owned_});
            Kokkos::deep_copy(exec_, destination, prefix);
        }
    }

    /// @brief Selects the first slot or the slot replacing the oldest accepted level.
    /// @return Slot index (0 or 1) to overwrite with the next accepted step.
    [[nodiscard]] std::size_t next_slot() const noexcept {
        return size_ == 0 || capacity_ == 1 ? 0 : 1 - latest_;
    }

    /// @brief Records the latest slot after its copies have been queued.
    /// @param slot Index of the newly accepted layer.
    void publish(std::size_t slot) noexcept {
        latest_ = slot;
        if (size_ < capacity_) ++size_;
    }

    /// @brief Constructs the requested sequence of accepted descriptors.
    /// @tparam Layers Number of layers requested by the time scheme.
    /// @tparam MakeLevel Host callable constructing a TimeLevel for a slot.
    /// @param level Factory binding the field and multiplier in the selected slot.
    /// @return History descriptors in descending time order.
    template<std::size_t Layers, class MakeLevel>
    auto build_history(const MakeLevel& level) const {
        static_assert(Layers == 1 || Layers == 2);
        mpi::require(size_ >= Layers, "Transient: insufficient accepted history");
        if constexpr (Layers == 1) return time_history(level(latest_));
        else return time_history(level(latest_), level(1 - latest_));
    }
};

} // namespace krona::transport::transient
