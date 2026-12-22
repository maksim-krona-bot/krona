#pragma once

#include <krona/fields/component.hpp>
#include <krona/fields/fields_view.hpp>
#include <krona/mpi/error.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace krona::fields {

namespace detail {

/// @brief Base slot storing one component descriptor under a unique compile-time index.
/// The index gives each component its own slot, even when the descriptor types match.
/// @tparam I Zero-based component index in the pack.
/// @tparam Component ComponentDescriptor type for slot I.
template<std::size_t I, class Component>
struct PackSlot {
    Component descriptor; ///< Descriptor borrowing component I's values and stride.
};

/// @brief Primary template specialized below to inherit one PackSlot per component.
/// @tparam Indices Index sequence matching Components.
/// @tparam Components ComponentDescriptor types stored in the pack.
template<class Indices, class... Components>
struct PackStorage;

/// @brief Flat, device-copyable storage for a tuple of component descriptors.
/// @tparam I Zero-based indices matching Components.
/// @tparam Components ComponentDescriptor types stored in order.
template<std::size_t... I, class... Components>
struct PackStorage<std::index_sequence<I...>, Components...> : PackSlot<I, Components>... {
    /// @brief Initializes every component slot from the supplied descriptors.
    /// @param c Component descriptors in pack order.
    KOKKOS_INLINE_FUNCTION explicit PackStorage(Components... c) : PackSlot<I, Components>{c}... {}

    /// @brief Returns the descriptor stored in slot C.
    /// @tparam C Zero-based component index.
    /// @return Copy of the ComponentDescriptor at slot C.
    template<std::size_t C>
    KOKKOS_INLINE_FUNCTION auto descriptor() const {
        using Component = std::tuple_element_t<C, std::tuple<Components...>>;
        return static_cast<const PackSlot<C, Component>&>(*this).descriptor;
    }
};

/// @brief Returns how many scalar components one pack input contributes.
/// @tparam Input Rank-one Kokkos view, FieldView, or ComponentPack.
/// @return Component count of Input (1 for a rank-one Kokkos view).
template<class Input>
constexpr std::size_t pack_width() {
    if constexpr (Kokkos::is_view<Input>::value) {
        static_assert(Input::rank == 1, "Fields: use a FieldView or rank-one component views");
        return 1;
    } else {
        static_assert(Input::components > 0);
        return static_cast<std::size_t>(Input::components);
    }
}

/// @brief Extracts the C-th flattened component view from a list of pack inputs.
/// @tparam C Zero-based flattened component index across the remaining inputs.
/// @tparam First Type of the leading input.
/// @tparam Rest Types of the remaining inputs.
/// @param first Leading input view or pack.
/// @param rest Remaining input views or packs.
/// @return Rank-one Kokkos view for component C.
template<std::size_t C, class First, class... Rest>
auto packed_input_component(const First& first, const Rest&... rest) {
    constexpr auto width = pack_width<First>();
    // For pack(density, velocity), C = 2 skips density and selects velocity's component 1.
    if constexpr (C < width) {
        if constexpr (Kokkos::is_view<First>::value) return first;
        else if constexpr (requires { first.template component<C>(); })
            return first.template component<C>();
        else return first.component(static_cast<int>(C));
    } else return packed_input_component<C-width>(rest...);
}

/// @brief Returns the entity count of one pack input.
/// @tparam Input Rank-one Kokkos view, FieldView, or ComponentPack.
/// @param input Source view or pack.
/// @return Number of entities along extent 0.
template<class Input>
std::size_t pack_extent(const Input& input) {
    if constexpr (Kokkos::is_view<Input>::value) return input.extent(0);
    else return input.size();
}

} // namespace detail

/// @brief Groups borrowed numeric components so a kernel can use them together.
/// @tparam Components One ComponentDescriptor type per component, in order.
/// Component types and strides may differ. Their memory space must match.
/// @details Create a pack with pack(...) to use the shortest input length as its size.
/// Keep all backing allocations alive until the last kernel or copy finishes.
template<class... Components>
class ComponentPack : private detail::PackStorage<std::index_sequence_for<Components...>, Components...> {
    static_assert(sizeof...(Components) > 0);
    using Storage = detail::PackStorage<std::index_sequence_for<Components...>, Components...>;
    using First = std::tuple_element_t<0, std::tuple<Components...>>;
    using Scalar = std::common_type_t<std::remove_const_t<typename Components::value_type>...>;
    static constexpr bool any_const = (std::is_const_v<typename Components::value_type> || ...);
    static_assert((std::is_arithmetic_v<std::remove_const_t<typename Components::value_type>> && ...),
                  "Fields: packed components must have arithmetic scalar types");
public:
    using value_type = std::conditional_t<any_const, const Scalar, Scalar>;
    using memory_space = typename First::memory_space;
    static constexpr std::size_t components = sizeof...(Components);
    static constexpr bool homogeneous =
        (std::is_same_v<std::remove_const_t<typename First::value_type>,
                        std::remove_const_t<typename Components::value_type>> && ...);
    static constexpr bool writable = homogeneous && !any_const;
    static_assert((std::is_same_v<memory_space, typename Components::memory_space> && ...),
                  "Fields: packed components must share one memory space");

    /// @brief Builds a pack from component descriptors with a caller-supplied common length.
    /// @param extent Number of entities each supplied descriptor must be able to access.
    /// @param c Descriptors with valid pointers and strides for that range, in pack order.
    KOKKOS_INLINE_FUNCTION explicit ComponentPack(std::size_t extent, Components... c)
        : Storage(c...), extent_(extent) {}

    /// @brief Returns the common entity count covered by the pack.
    /// @return Number of entities each descriptor is expected to cover.
    KOKKOS_INLINE_FUNCTION std::size_t size() const { return extent_; }
    /// @brief Reports whether the pack contains zero entities.
    /// @return True if size() is 0.
    KOKKOS_INLINE_FUNCTION bool empty() const { return extent_ == 0; }

    /// @brief Accesses a component in its original scalar type and with its own write permissions.
    /// @tparam C Zero-based component index known at compile time.
    /// @param entity Local index in [0, size()).
    /// @return Reference to component C at the given entity.
    template<std::size_t C>
    KOKKOS_INLINE_FUNCTION decltype(auto) get(std::size_t entity) const {
        static_assert(C < components);
        KOKKOS_ASSERT(entity < extent_);
        const auto c = this->template descriptor<C>();
        return (c.data[entity*c.stride]);
    }

    /// @brief Borrows a rank-one view of one component, limited to size() entities.
    /// @tparam C Zero-based component index known at compile time.
    /// @return Unmanaged rank-one strided Kokkos view with the component's original scalar type.
    template<std::size_t C>
    KOKKOS_INLINE_FUNCTION auto component() const {
        static_assert(C < components);
        const auto c = this->template descriptor<C>();
        using T = typename decltype(c)::value_type;
        using View = Kokkos::View<T*, Kokkos::LayoutStride, memory_space,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        return View(c.data, Kokkos::LayoutStride(extent_, c.stride));
    }

    /// @brief Accesses a component selected at runtime.
    /// @param entity Local index in [0, size()).
    /// @param c Component index in [0, components).
    /// @return Reference for homogeneous packs (read-only if any input is const), or a common-type value for mixed packs.
    /// @details Use get<C>() or component<C>() to write to a mutable component of a mixed pack.
    KOKKOS_INLINE_FUNCTION decltype(auto) operator()(std::size_t entity, std::size_t c) const {
        KOKKOS_ASSERT(entity < extent_ && c < components);
        return access(entity, c, std::index_sequence_for<Components...>{});
    }

    /// @brief Borrows the same values with read-only access to every component.
    /// @return ComponentPack whose descriptors all use const value types.
    KOKKOS_INLINE_FUNCTION auto as_const() const
    { return read_only(std::index_sequence_for<Components...>{}); }

private:
    std::size_t extent_; ///< Common entity count valid across all stored descriptors.

    /// @brief Dispatches runtime component index c across compile-time slots starting at First.
    /// @tparam First Leading compile-time component index.
    /// @tparam Rest Remaining compile-time component indices covering `(First, components)`.
    /// @param entity Local index in [0, size()).
    /// @param c Runtime component index in [0, components).
    /// @return Reference for homogeneous packs, or converted common-type value for mixed packs.
    template<std::size_t First, std::size_t... Rest>
    KOKKOS_INLINE_FUNCTION std::conditional_t<homogeneous, value_type&, Scalar>
    access(std::size_t entity, std::size_t c, std::index_sequence<First, Rest...>) const {
        if constexpr (sizeof...(Rest) == 0) {
            if constexpr (homogeneous) return this->template get<First>(entity);
            else return static_cast<Scalar>(this->template get<First>(entity));
        } else {
            if (c == First) {
                if constexpr (homogeneous) return this->template get<First>(entity);
                else return static_cast<Scalar>(this->template get<First>(entity));
            }
            return access(entity, c, std::index_sequence<Rest...>{});
        }
    }

    /// @brief Converts slot I's descriptor to a const-element descriptor.
    /// @tparam I Zero-based component index.
    /// @return Read-only ComponentDescriptor sharing the same pointer and stride.
    template<std::size_t I>
    KOKKOS_INLINE_FUNCTION auto const_descriptor() const {
        const auto c = this->template descriptor<I>();
        using T = const std::remove_const_t<typename decltype(c)::value_type>;
        return ComponentDescriptor<T, memory_space>{c.data, c.stride};
    }

    /// @brief Rebuilds the pack with read-only descriptors for every slot.
    /// @tparam I Zero-based component indices covering [0, components).
    /// @return ComponentPack with const value types on every component.
    template<std::size_t... I>
    KOKKOS_INLINE_FUNCTION auto read_only(std::index_sequence<I...>) const
    { return ComponentPack<decltype(const_descriptor<I>())...>{extent_, const_descriptor<I>()...}; }
};

template<class... Components>
ComponentPack(std::size_t, Components...) -> ComponentPack<Components...>;

namespace detail {

/// @brief Builds a ComponentPack by extracting descriptors for flattened component indices I.
/// @tparam I Zero-based flattened component indices across inputs.
/// @tparam Inputs Types of the views or packs being combined.
/// @param extent Common entity count assigned to the resulting pack.
/// @param inputs Views or packs supplying the component descriptors.
/// @return ComponentPack borrowing all flattened components.
template<std::size_t... I, class... Inputs>
auto make_component_pack(std::size_t extent, std::index_sequence<I...>, const Inputs&... inputs)
{ return ComponentPack{extent, descriptor_from_view(packed_input_component<I>(inputs...))...}; }

} // namespace detail

/// @brief Borrows components in argument order, keeping the order within each input.
/// @tparam First Type of the first field view, rank-one Kokkos view or existing pack.
/// @tparam Rest Types of any further inputs, in the same forms as First.
/// @param first First input. For example, pack(density, velocity) puts density before x, y and z.
/// @param rest Any further inputs. Entity i must refer to the intended entry in every input.
/// @return A borrowed pack whose size is the shortest input length.
/// @details This is a host operation that only builds descriptors. Keep the allocations alive for all users.
template<class First, class... Rest>
[[nodiscard]] auto pack(First first, Rest... rest) {
    constexpr auto width = detail::pack_width<First>() + (detail::pack_width<Rest>() + ... + 0);
    std::size_t extent = detail::pack_extent(first);
    ((extent = extent < detail::pack_extent(rest) ? extent : detail::pack_extent(rest)), ...);
    return detail::make_component_pack(extent, std::make_index_sequence<width>{}, first, rest...);
}

/// @brief Returns a copy of an existing pack's descriptors.
/// @tparam Components Descriptor types already stored in the pack.
/// @param packed Existing component pack to copy by descriptor value.
/// @return Copy of packed sharing the same underlying allocations.
template<class... Components>
[[nodiscard]] auto pack(ComponentPack<Components...> packed) {
    return packed;
}

/// @brief Adapts one field; equivalent to pack(field).
/// @tparam Field Type of the input view or pack.
/// @param field Input view or pack to wrap.
/// @return ComponentPack borrowing field's components.
template<class Field>
[[nodiscard]] auto field_pack(Field field) { return pack(field); }

} // namespace krona::fields
