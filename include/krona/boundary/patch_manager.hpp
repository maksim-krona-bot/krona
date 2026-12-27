#pragma once

#include <krona/boundary/detail/config_binding.hpp>
#include <krona/boundary/dispatch.hpp>
#include <krona/boundary/layout.hpp>
#include <krona/boundary/profiles.hpp>

#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace krona::boundary {

/// @brief Default host policy for conditions with optional validate<Exec>(PatchRange) hooks.
struct PatchPolicy {
    static constexpr const char* label = "boundary/for_each_face"; ///< Kernel label for face traversal.

    /// @brief Marks conditions that require a separate flux law during evaluation.
    /// @tparam C Concrete patch condition.
    template<class C>
    static constexpr bool needs_law = false;

    /// @brief Checks the provider metadata for one local range.
    /// @tparam Exec Execution space reading the condition.
    /// @tparam C Bound condition or provider.
    /// @param condition Provider retained in the host slot.
    /// @param range Labelled or unlabelled patch interval, possibly empty.
    template<class Exec, class C>
    static void validate(const C& condition, PatchRange range) {
        profile::validate<Exec>(condition, range);
    }
};

/// @brief Owns typed patch assignments and borrows the layout shared by boundary operators.
/// @tparam Layout BoundaryLayout specifying the arithmetic type and execution space.
/// @tparam Conditions Host std::variant with std::monostate and each allowed concrete condition.
/// @tparam Policy Host binding policy following PatchPolicy. An optional prepare(C) returns a prepared C.
/// @details All labelled patches participate in validation, including those with no local faces.
/// Only nonempty ranges reach the visitor. The variant and the binding policy stay on the host.
template<class Layout, class Conditions, class Policy = PatchPolicy>
class PatchManager {
    using Exec = typename Layout::execution_space;
    static_assert(std::is_copy_constructible_v<Conditions>, "Patch conditions must be copy constructible");

public:
    using layout_type = Layout;                          ///< Borrowed mesh layout.
    using memory_space = typename Layout::memory_space;  ///< Address space of the mesh.
    using real_type = typename Layout::real_type;        ///< Arithmetic type of the face context.

    /// @brief Creates unassigned slots for every patch.
    /// @param layout Caller-owned layout at a fixed address.
    /// @param policy Optional per-manager preparation and validation policy.
    explicit PatchManager(const Layout& layout, Policy policy = {})
        : layout_(&layout), policy_(std::move(policy)) {
        execution::require_kokkos();
        mpi::guarded([&] {
            const auto count = catalog().patches().size();
            slots_.reserve(count);
            for (std::size_t p = 0; p < count; ++p)
                slots_.emplace_back(std::in_place_type<std::monostate>);
        });
    }

    PatchManager(const Layout&&, Policy = {}) = delete;
    PatchManager(const PatchManager&) = delete;
    PatchManager& operator=(const PatchManager&) = delete;
    PatchManager(PatchManager&&) = delete;
    PatchManager& operator=(PatchManager&&) = delete;

    /// @brief Replaces one labelled binding. Call finalize() before the next traversal.
    /// @tparam C Registered condition type.
    /// @param id Mesh patch ID.
    /// @param condition Condition and its borrowed or owned providers.
    template<class C>
    void set(mesh::PatchId id, C condition) {
        mpi::require(id >= 0 && static_cast<std::size_t>(id) < slots_.size(),
                     "Boundary: unknown patch ID");
        const auto p = static_cast<std::size_t>(id);
        mpi::guarded([&] { bind(slots_[p], catalog().patches()[p].range, std::move(condition)); });
    }

    /// @brief Replaces the common condition for faces without a patch label.
    /// @tparam C Registered condition type.
    /// @param condition Condition for the unlabelled range.
    template<class C>
    void set_unlabelled(C condition) {
        mpi::guarded([&] { bind(unlabelled_, catalog().unlabelled(), std::move(condition)); });
    }

    /// @brief Checks completeness and provider metadata and caches the flux-law requirement.
    /// @details This host operation performs no mesh traversal, communication or kernel launch.
    void finalize() {
        mpi::guarded([&] {
            needs_law_ = false;
            const auto inspect = [&](PatchRange range, const auto& condition) {
                using C = std::remove_cvref_t<decltype(condition)>;
                policy_.template validate<Exec>(condition, range);
                needs_law_ = needs_law_ || Policy::template needs_law<C>;
            };
            for (std::size_t p = 0; p < slots_.size(); ++p) {
                mpi::require(!std::holds_alternative<std::monostate>(slots_[p]),
                             "Boundary: missing condition on a labelled patch");
                visit(catalog().patches()[p].range, slots_[p], inspect);
            }
            mpi::require(!catalog().needs_unlabelled() || !std::holds_alternative<std::monostate>(unlabelled_),
                         "Boundary: unlabelled faces need an explicit condition");
            visit(catalog().unlabelled(), unlabelled_, inspect);
            finalized_ = true;
        });
    }

    /// @brief Reports the state of the current assignments.
    /// @return True after finalize() and until a binding changes.
    [[nodiscard]] bool finalized() const noexcept { return finalized_; }

    /// @brief Visits nonempty labelled patches in catalog order, followed by the unlabelled range.
    /// @tparam Visitor Host callback accepting (PatchRange, concrete condition).
    /// @param visitor Callback called synchronously while each condition is borrowed.
    template<class Visitor>
    void for_each_patch(Visitor&& visitor) const {
        require_finalized();
        mpi::guarded([&] {
            const auto patches = catalog().patches();
            for (std::size_t p = 0; p < slots_.size(); ++p)
                if (!patches[p].range.empty()) visit(patches[p].range, slots_[p], visitor);
            const auto range = catalog().unlabelled();
            if (!range.empty()) visit(range, unlabelled_, visitor);
        });
    }

    /// @brief Submits a device callback on all local boundary faces.
    /// @tparam Sink Device callable accepting (FaceContext, condition).
    /// @param sink Callback copied into each typed kernel.
    /// @param time Physical time passed to the face context.
    template<class Sink>
    void for_each_face_async(Sink sink, real_type time = 0) const {
        boundary::for_each_face_async(*this, std::move(sink), time, Policy::label);
    }

    /// @brief Returns the shared layout.
    /// @return Layout borrowed at construction.
    [[nodiscard]] const Layout& layout() const noexcept { return *layout_; }
    /// @brief Returns local ranges and mesh patch names.
    /// @return Host catalog owned by the layout.
    [[nodiscard]] const PatchCatalog& catalog() const noexcept { return layout_->catalog(); }
    /// @brief Returns geometry for device evaluation.
    /// @return Borrowed geometry arrays.
    [[nodiscard]] auto geometry_view() const noexcept { return layout_->geometry_view(); }
    /// @brief Returns the instance that orders boundary work.
    /// @return Execution space instance owned by the layout.
    [[nodiscard]] const Exec& execution_space() const noexcept { return layout_->execution_space_instance(); }
    /// @brief Returns the extent required for cell and boundary values.
    /// @return Number of owned cells, ghost cells and boundary slots.
    [[nodiscard]] std::size_t required_field_size() const noexcept { return layout_->required_field_size(); }
    /// @brief Returns the size needed for owner-only inputs.
    /// @return Number of owned cells on this rank.
    [[nodiscard]] std::size_t owned_cells() const noexcept { return layout_->owned_cells(); }

    /// @brief Checks the current assignments before querying their requirements.
    /// @return True if any assigned condition needs a flux law, even on an empty local range.
    [[nodiscard]] bool needs_flux_law() const {
        require_finalized();
        return needs_law_;
    }

protected:
    /// @brief Gives specialized managers access to their preparation policy.
    /// @return Host policy stored with the bindings.
    [[nodiscard]] const Policy& policy() const noexcept { return policy_; }

    /// @brief Checks that the current assignments passed validation.
    void require_finalized() const {
        mpi::require(finalized_, "Boundary: call finalize() after assigning conditions");
    }

    /// @brief Replaces all assignments, including any previous unlabelled condition.
    /// @tparam Config Configuration with named patches and an optional unlabelled entry.
    /// @tparam Resolve Host callback translating a specification into one registered condition.
    /// @param config Complete mesh configuration in the same order on all participating ranks.
    /// @param resolve Callable accepting (specification, local range, assign).
    template<class Config, class Resolve>
    void configure_patches(const Config& config, Resolve&& resolve) {
        mpi::guarded([&] {
            finalized_ = false;
            detail::bind_configured_patches(catalog(), config.patches, [&](const auto& entry, PatchRange range) {
                resolve(entry.condition, range, [&](auto condition) {
                    bind(slots_[static_cast<std::size_t>(entry.patch_id)], range, std::move(condition));
                });
            });
            unlabelled_.template emplace<std::monostate>();
            if (config.unlabelled) {
                const auto range = catalog().unlabelled();
                resolve(*config.unlabelled, range, [&](auto condition) {
                    bind(unlabelled_, range, std::move(condition));
                });
            }
        });
    }

private:
    const Layout* layout_;                                       ///< Stable caller-owned layout.
    [[no_unique_address]] Policy policy_;                        ///< Host policy, optionally containing a physical model.
    std::vector<Conditions> slots_;                              ///< One condition per labelled patch ID.
    Conditions unlabelled_{std::in_place_type<std::monostate>};  ///< Binding for the remaining faces.
    bool finalized_ = false;                                     ///< True once the complete set has passed validation.
    bool needs_law_ = false;                                     ///< Cached requirement for the finalized bindings.

    /// @brief Prepares and validates a typed condition before replacing a slot.
    /// @tparam C Concrete registered condition, possibly nonassignable.
    /// @param slot Variant belonging to the patch.
    /// @param range Local interval used to validate the condition.
    /// @param condition New binding with its providers.
    template<class C>
    void bind(Conditions& slot, PatchRange range, C condition) {
        static_assert(!std::is_same_v<C, std::monostate> && std::is_constructible_v<Conditions, C>,
                      "Register the condition type in the boundary manager");
        finalized_ = false;
        const auto store = [&](C&& prepared) {
            policy_.template validate<Exec>(prepared, range);
            slot.template emplace<C>(std::move(prepared));
        };
        if constexpr (requires { policy_.prepare(std::move(condition)); })
            store(policy_.prepare(std::move(condition)));
        else
            store(std::move(condition));
    }

    /// @brief Unwraps a host variant without exposing the unassigned marker to callbacks.
    /// @tparam Visitor Host callback for every registered condition type.
    /// @param range Local interval, including empty ranges during validation.
    /// @param slot Binding to inspect.
    /// @param visitor Callback receiving the interval and concrete condition.
    template<class Visitor>
    static void visit(PatchRange range, const Conditions& slot, Visitor& visitor) {
        std::visit([&](const auto& c) {
            if constexpr (!std::is_same_v<std::remove_cvref_t<decltype(c)>, std::monostate>)
                visitor(range, c);
        }, slot);
    }
};

} // namespace krona::boundary
