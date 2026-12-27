#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <transport/mesh_fixture.hpp>

#include <krona/boundary/patch_manager.hpp>
#include <krona/boundary/projected_view.hpp>
#include <krona/boundary/scalar/fill.hpp>
#include <krona/boundary/scalar/status.hpp>
#include <krona/mesh/device/mesh_storage.hpp>

#include <array>
#include <type_traits>
#include <variant>

namespace projection_tests {

using namespace krona;
using test::check;
namespace scalar = boundary::scalar;
using Exec = execution::ExecutionSpace;
using Space = Exec::memory_space;
using Real = ComputeReal;
using Layout = boundary::BoundaryLayout<Exec, Real>;
using Field = Kokkos::View<Real*, Space>;

/// @brief Prescribed interface data in the source problem.
struct Interface {
    Real initial; ///< Temperature at time zero.
};

/// @brief Insulated surface in the source problem.
struct Insulated {};

using Manager = boundary::PatchManager<Layout, std::variant<std::monostate, Interface, Insulated>>;

/// @brief Samples the interface temperature at the requested time on the device.
struct Ramp {
    Real initial; ///< Temperature at time zero.

    /// @brief Adds one temperature unit per time unit.
    /// @param c Current boundary face and time.
    /// @return Prescribed temperature.
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>& c) const {
        return initial + c.time;
    }
};

/// @brief Supplies temperature conditions without constructing another patch catalog.
struct Temperature {
    int* calls; ///< Counts host visits to nonempty patches.

    /// @brief Maps interface data to a time profile and insulation to a zero gradient.
    /// @tparam C Source condition.
    /// @tparam Emit Synchronous consumer of the scalar condition.
    /// @param condition Current patch binding.
    /// @param range Local interval being translated.
    /// @param emit Callback for the mapped condition.
    template<class C, class Emit>
    void operator()(const C& condition, boundary::PatchRange range, const Emit& emit) const {
        check(!range.empty(), "Projection called for an empty patch");
        ++*calls;
        if constexpr (std::is_same_v<C, Interface>)
            emit(scalar::fixed_value<Real>(Ramp{condition.initial}));
        else
            emit(scalar::NormalGradient<Real>{0});
    }
};

using Projection = boundary::ProjectedView<Manager, Temperature>;
static_assert(!std::is_constructible_v<Projection, Manager&&, Temperature>);
static_assert(!std::is_constructible_v<Manager, Layout&&>);

/// @brief Exercises multiple fills, a change of condition type and empty local patches.
/// @param exec Instance shared by layout, manager, storage and diagnostics.
void live(const Exec& exec) {
    const auto fixture = test::transport_mesh::bar(mpi::CommView::world(), false, true);
    const auto& m = fixture.host;
    mesh::device::MeshStorage<Exec> mesh(m, {}, exec);
    Layout layout(m, mesh.view(), exec);
    Manager source(layout);
    int calls = 0;
    const boundary::ProjectedView view{source, Temperature{&calls}};
    source.set(0, Interface{300});
    source.set(1, Insulated{});
    source.finalize();
    check(view.finalized() && &view.layout() == &layout, "Projection lost its source layout or state");

    Field field("temperature", view.required_field_size() + 1);
    scalar::Status<Exec> status(exec);
    const auto fill = [&](Real time, Real left, Real right) {
        calls = 0;
        Kokkos::deep_copy(exec, field, Real{5});
        status.begin_async();
        scalar::fill_component_async(view, field, status, {}, {}, time);
        status.check();
        check(calls == m.n_faces - m.n_inner_faces, "Each one-face patch must be mapped once");
        const auto values = test::host_snapshot(exec, field);
        for (std::size_t i = 0; i < static_cast<std::size_t>(m.n_cells); ++i)
            check(values(i) == Real{5}, "A cell or ghost was overwritten");
        for (LocalIndex f = m.n_inner_faces; f < m.n_faces; ++f) {
            const auto slot = static_cast<std::size_t>(m.n_cells + f - m.n_inner_faces);
            const auto expected = m.face_patch[static_cast<std::size_t>(f)] == 0 ? left : right;
            check(values(slot) == expected, "Incorrect value in projected boundary slot");
        }
        check(values(view.required_field_size()) == Real{5}, "Overwrote the trailing sentinel");
    };
    fill(2, 302, 5);
    fill(4, 304, 5);
    source.set(0, Insulated{});
    source.set(1, Interface{350});
    check(!view.finalized(), "Projection stayed finalized after rebinding");
    source.finalize();
    fill(6, 5, 356);
}

/// @brief Metadata-only gradient provider with insufficient storage for the owned cells.
struct ShortCorrection {
    struct Gradients {
        /// @brief Reports an empty gradient array.
        /// @return Zero entries.
        [[nodiscard]] std::size_t size() const { return 0; }
    } gradients; ///< Storage metadata used before launching the kernel.

    /// @brief Stub for a kernel which must never be submitted.
    /// @return Zero increment.
    KOKKOS_INLINE_FUNCTION Real operator()(const boundary::FaceContext<Real>&) const { return 0; }
};

/// @brief Invalid projection or input to exercise.
enum class Fault { Dirty, Missing, Duplicate, Range, Law, Gradient };

/// @brief Triggers one contract violation on a nonempty mesh.
/// @param exec Execution instance for this test.
/// @param fault Invalid binding, mapping or correction to exercise.
void reject(const Exec& exec, Fault fault) {
    const auto fixture = test::transport_mesh::bar(mpi::CommView::world());
    mesh::device::MeshStorage<Exec> mesh(fixture.host, {}, exec);
    Layout layout(fixture.host, mesh.view(), exec);
    Manager source(layout);
    source.set(0, Insulated{});
    source.set(1, Insulated{});
    source.finalize();
    const boundary::ProjectedView view{source, [fault](const auto&, const auto& emit) {
        if (fault == Fault::Missing) return;
        if (fault == Fault::Range) {
            emit(scalar::fixed_value<Real>(boundary::profile::PatchValues<Real, Space>{}));
        } else if (fault == Fault::Law) {
            emit(scalar::FixedFlux<Real>{1});
        } else {
            emit(scalar::NormalGradient<Real>{0});
            if (fault == Fault::Duplicate) emit(scalar::FixedValue<Real>{1});
        }
    }};
    if (fault == Fault::Dirty) source.set(0, Interface{100});
    Field field("temperature", view.required_field_size());
    scalar::Status<Exec> status(exec);
    status.begin_async();
    if (fault == Fault::Gradient) scalar::fill_component_async(view, field, status, {}, ShortCorrection{});
    else scalar::fill_component_async(view, field, status);
    status.check();
}

} // namespace projection_tests

/// @brief Runs one patch manager or projection test.
/// @param argc,argv Harness arguments.
/// @return Harness exit code.
int main(int argc, char** argv) {
    using namespace projection_tests;
    const std::array cases{
        test::Case{"live", [](const Exec& e) { live(e); }},
        test::Case{"dirty", [](const Exec& e) { reject(e, Fault::Dirty); }},
        test::Case{"missing", [](const Exec& e) { reject(e, Fault::Missing); }},
        test::Case{"duplicate", [](const Exec& e) { reject(e, Fault::Duplicate); }},
        test::Case{"range", [](const Exec& e) { reject(e, Fault::Range); }},
        test::Case{"law", [](const Exec& e) { reject(e, Fault::Law); }},
        test::Case{"gradient", [](const Exec& e) { reject(e, Fault::Gradient); }}};
    return test::run(argc, argv, "boundary.projection", cases);
}
