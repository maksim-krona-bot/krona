#pragma once

#include <krona/fields/pack.hpp>
#include <krona/transport/scalar/detail/views.hpp>

#include <array>
#include <type_traits>
#include <utility>

namespace krona::transport::scalar::detail {

/// @brief Integrates one source sample into several component views in a single cell pass.
/// @tparam Real Arithmetic type for source densities and cell volumes.
/// @tparam InvalidSource Diagnostic slot for nonfinite source samples.
/// @tparam Volumes Readable cell volume view.
/// @tparam Pack Borrowed fields::ComponentPack of writable residuals.
/// @tparam Source Device provider returning one indexable sample per cell.
/// @tparam Flags Diagnostic writer with a BadSystem slot for invalid volumes and sums.
template<class Real, auto InvalidSource, class Volumes, class Pack, class Source, class Flags>
struct AddComponentSources {
    Volumes volumes; ///< Owned cell volumes.
    Pack output;     ///< Initialized component destinations with independent strides.
    Source source;   ///< Source densities ordered like the output components.
    Flags flags;     ///< Diagnostics of this assembly batch.

    /// @brief Exact value type stored by one component of a possibly mixed pack.
    /// @tparam C Output component index.
    template<std::size_t C>
    using Storage = std::remove_reference_t<decltype(std::declval<const Pack&>().template get<C>(0))>;

    /// @brief Checks one sum in the destination's own storage precision.
    /// @tparam C Index of the destination component.
    /// @param i Owned cell index.
    /// @param volume Positive cell volume.
    /// @param value Sampled source density.
    /// @param next Temporary storage for the checked sum.
    /// @return True when this component can be written.
    template<std::size_t C>
    KOKKOS_INLINE_FUNCTION bool prepare(std::size_t i, Real volume, Real value, typename Pack::value_type& next) const {
        using Value = Storage<C>;
        if (!Kokkos::isfinite(value)) {
            flags.set(InvalidSource);
            return false;
        }
        const Value sum = output.template get<C>(i) + static_cast<Value>(value * volume);
        if (!Kokkos::isfinite(sum)) {
            flags.set(Flags::slot_type::BadSystem);
            return false;
        }
        next = sum;
        return true;
    }

    /// @brief Commits the cell only after checking all its components.
    /// @tparam C Output component indices.
    /// @param i Owned cell index.
    /// @param volume Positive cell volume.
    template<std::size_t... C>
    KOKKOS_INLINE_FUNCTION void add(std::size_t i, Real volume, std::index_sequence<C...>) const {
        const auto sample = source(i);
        Kokkos::Array<typename Pack::value_type, Pack::components> next;
        if ((prepare<C>(i, volume, static_cast<Real>(sample[C]), next[C]) && ...)) {
            ((output.template get<C>(i) = static_cast<Storage<C>>(next[C])), ...);
        }
    }

    /// @brief Samples the provider once for this owned cell.
    /// @param i Owned cell index.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
        const Real volume = static_cast<Real>(volumes(i));
        if (!Kokkos::isfinite(volume) || !(volume > Real{0})) {
            flags.set(Flags::slot_type::BadSystem);
            return;
        }
        add(i, volume, std::make_index_sequence<Pack::components>{});
    }
};

/// @brief Checks and submits an additive source for a pack of independent equations.
/// @tparam Real Arithmetic type for the volume integral.
/// @tparam InvalidSource Error slot used when a source sample is invalid.
/// @tparam Exec Execution space for submission.
/// @tparam Volumes Borrowed volume view validated by the caller.
/// @tparam Components Writable floating-point component descriptors.
/// @tparam Source Cell provider of an indexable source vector.
/// @tparam Flags Device writer for the caller's diagnostics.
/// @param exec Execution instance of the open batch.
/// @param volumes Valid cell volumes covering the owned prefix.
/// @param owned Number of owned cells.
/// @param output Initialized residual components.
/// @param source Source density provider.
/// @param flags Device flags for the open batch.
template<class Real, auto InvalidSource, class Exec, class Volumes, class... Components, class Source, class Flags>
void add_component_sources(const Exec& exec, Volumes volumes, std::size_t owned,
                           fields::ComponentPack<Components...> output, Source source, Flags flags) {
    using Pack = decltype(output);
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    static_assert(Kokkos::SpaceAccessibility<Exec, typename Pack::memory_space>::accessible);
    static_assert((std::is_floating_point_v<typename Components::value_type> && ...));
    static_assert((!std::is_const_v<typename Components::value_type> && ...));
    mpi::require(output.size() >= owned, "Transport source: undersized component pack");
    if (owned == 0) return;
    const auto pointers = [&]<std::size_t... C>(std::index_sequence<C...>) {
        return std::array<const void*, sizeof...(C)>{output.template component<C>().data()...};
    }(std::index_sequence_for<Components...>{});
    for (std::size_t a = 0; a < pointers.size(); ++a)
        for (std::size_t b = a + 1; b < pointers.size(); ++b)
            mpi::require(pointers[a] != pointers[b], "Transport source: duplicate residual components");
    mpi::guarded([&] {
        Kokkos::parallel_for("transport/add_component_sources", Range(exec, 0, owned),
            AddComponentSources<Real, InvalidSource, Volumes, Pack, Source, Flags>{volumes, output, source, flags});
    });
}

} // namespace krona::transport::scalar::detail
