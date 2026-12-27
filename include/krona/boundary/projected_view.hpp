#pragma once

#include <krona/boundary/detail/config_binding.hpp>
#include <krona/boundary/dispatch.hpp>
#include <krona/boundary/profiles.hpp>

#include <utility>

namespace krona::boundary {

/// @brief Presents a different condition for each active patch of a borrowed boundary.
/// @tparam Manager Finalizable boundary manager or another projected view.
/// @tparam Projection Const host callable taking (condition, range, emit) or (condition, emit).
/// @details Call emit(mapped_condition) exactly once. The mapping runs at traversal time. It can
/// choose different concrete types per patch and pass providers through to device evaluation.
/// Keep the source alive at a fixed address and finish outstanding work before rebinding it.
template<class Manager, class Projection>
class ProjectedView {
public:
    using manager_type = Manager;                        ///< Source of typed conditions.
    using layout_type = typename Manager::layout_type;   ///< Shared layout.
    using memory_space = typename Manager::memory_space; ///< Memory space of the mesh.
    using real_type = typename Manager::real_type;       ///< Face arithmetic type.

    /// @brief Borrows the source and stores the mapping by value.
    /// @param source Lvalue providing the current conditions, geometry and execution instance.
    /// @param projection Mapping from one source condition to one projected condition.
    explicit ProjectedView(const Manager& source, Projection projection = {})
        : source_(&source), projection_(std::move(projection)) {}

    ProjectedView(const Manager&&, Projection = {}) = delete;

    /// @brief Maps each nonempty patch on the host, preserving its exact range.
    /// @tparam Visitor Host callable accepting (PatchRange, mapped condition).
    /// @param visitor Synchronous callback. Copy any condition data needed beyond the callback.
    template<class Visitor>
    void for_each_patch(Visitor&& visitor) const {
        source_->for_each_patch([&](PatchRange range, const auto& condition) {
            detail::resolve_once(projection_, condition, range, [&](const auto& mapped) {
                profile::validate<typename layout_type::execution_space>(mapped, range);
                visitor(range, mapped);
            }, "Boundary projection");
        });
    }

    /// @brief Launches the sink with the projected condition at each local boundary face.
    /// @tparam Sink Device callable accepting (FaceContext, mapped condition).
    /// @param sink Device callback copied to each kernel.
    /// @param time Physical time used in the face context.
    template<class Sink>
    void for_each_face_async(Sink sink, real_type time = 0) const {
        boundary::for_each_face_async(*this, std::move(sink), time, "boundary/projected/for_each_face");
    }

    /// @brief Reports the current source state.
    /// @return False after the manager changes until it is finalized again.
    [[nodiscard]] bool finalized() const noexcept { return source_->finalized(); }
    /// @brief Returns the original mesh layout.
    /// @return Caller-owned layout.
    [[nodiscard]] const layout_type& layout() const noexcept { return source_->layout(); }
    /// @brief Returns the names and local ranges of the original patches.
    /// @return Shared patch catalog.
    [[nodiscard]] const PatchCatalog& catalog() const noexcept { return source_->catalog(); }
    /// @brief Returns the borrowed face geometry.
    /// @return Device mesh descriptors.
    [[nodiscard]] auto geometry_view() const noexcept { return source_->geometry_view(); }
    /// @brief Returns the execution instance that orders submissions.
    /// @return Instance shared with the source.
    [[nodiscard]] const auto& execution_space() const noexcept { return source_->execution_space(); }
    /// @brief Returns the number of owner cells.
    /// @return Length required for cell-local gradients.
    [[nodiscard]] std::size_t owned_cells() const noexcept { return source_->owned_cells(); }
    /// @brief Returns the extent of a field with boundary slots.
    /// @return Number of owned cells, ghosts and boundary faces.
    [[nodiscard]] std::size_t required_field_size() const noexcept { return source_->required_field_size(); }

private:
    const Manager* source_;                         ///< Stable source of the current bindings.
    [[no_unique_address]] Projection projection_;   ///< Host-only mapping applied during traversal.
};

} // namespace krona::boundary
