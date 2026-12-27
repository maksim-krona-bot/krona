# Patch managers and projections

Use a [scalar manager](boundary-scalar.md) to bind scalar formulas and a [physical manager](boundary-physical.md) to prepare flow conditions with a model. Both use `boundary::PatchManager` to store typed conditions. Each manager borrows a `BoundaryLayout`. Multiple managers can share one layout.

Use `boundary::ProjectedView` when a second equation derives its conditions from an existing set of bindings. The view stores a pointer to the source and a copy
of the mapping. It has no patch array or per-face storage of its own.

## Choose a CMake target

| Target | Use |
| --- | --- |
| `krona::boundary_core` | Layout, patch assignment, providers, projections and face dispatch |
| `krona::boundary_scalar_ops` | Scalar relations, diagnostics and extended component filling |
| `krona::boundary_scalar` | Scalar manager with TOML and CSV configuration support |
| `krona::boundary_physical` | Physical manager, flow models and physical configuration support |

## Derive temperature from interface data

The example uses patch 0 for a heater and patch 1 for insulation. The source stores interface parameters that other equations may also use. A host mapping selects a scalar condition per patch. Its temperature provider runs on the device at the requested physical time.

```cpp
#include <krona/boundary/patch_manager.hpp>
#include <krona/boundary/projected_view.hpp>
#include <krona/boundary/scalar/fill.hpp>
#include <krona/boundary/scalar/status.hpp>

namespace bc = krona::boundary;
using Real = krona::ComputeReal;
using Exec = krona::execution::ExecutionSpace;
using Layout = bc::BoundaryLayout<Exec, Real>;

struct Heater {
    Real initial;
    Real rate;
    KOKKOS_INLINE_FUNCTION Real operator()(const bc::FaceContext<Real>& c) const {
        return initial + rate * c.time;
    }
};
struct Insulated {};
using Surfaces = bc::PatchManager<Layout, std::variant<std::monostate, Heater, Insulated>>;

template<class Field>
void fill_temperature(const Layout& layout, Field temperature, Real time) {
    Surfaces surfaces(layout);
    surfaces.set(0, Heater{300, 2});
    surfaces.set(1, Insulated{});
    surfaces.finalize();

    const bc::ProjectedView thermal{surfaces, [](const auto& surface, const auto& emit) {
        using C = std::remove_cvref_t<decltype(surface)>;
        if constexpr (std::is_same_v<C, Heater>)
            emit(bc::scalar::fixed_value<Real>(surface));
        else
            emit(bc::scalar::NormalGradient<Real>{0});
    }};

    bc::scalar::Status<Exec> status(thermal.execution_space());
    status.begin_async();
    bc::scalar::fill_component_async(thermal, temperature, status, {}, {}, time);
    status.check();
}
```

Supply a writable rank-one view covering `layout.required_field_size()`. The caller prepares cell values and any required ghosts. Only the boundary slots are filled. For repeated calls, keep the manager and the view across steps. A time change alone requires no rebinding.

In SIMPLE, `pressure_boundary_view(manager)` maps a pressure outlet to its prescribed pressure, retaining a spatial or temporal profile. `pressure_correction_boundary_view(manager)` maps the same outlet to zero. The two mappings share the physical bindings. The rules for supported walls and inlets belong to the incompressible operator.

## Traversal and lifetime

- Supply exactly one `std::monostate` and one alternative per condition type in the manager's variant. The default `PatchPolicy` calls the condition's optional `validate<Exec>(PatchRange)` hook. A derived policy can implement `prepare(C)`   to convert the input into a checked condition of the same type at binding time.
- Call `set(id, condition)` for every labelled patch on every rank, even if its local range is empty. Use `set_unlabelled(condition)` when the mesh has
  unlabelled boundary faces. Call `finalize()` after assigning or replacing conditions. All views observe the source's current finalization state.
- `for_each_patch(visitor)` invokes `visitor(range, condition)` synchronously on the host. For each nonempty range a projection calls its mapping as `mapping(condition, range, emit)` or `mapping(condition, emit)`. Call `emit(mapped)` exactly once. The view validates mapped providers against the original range. Keep MPI collectives outside these callbacks because ranks can visit different patches.
- `for_each_face_async(sink, time)` submits one kernel per active patch. The device receives a face context and the concrete condition. The variant, mapping and host visitor stay on the host. Use a provider for data that varies with the face or time. Copy mapped conditions into kernels by value.
- Keep the source at a fixed address for the lifetime of its views. This also applies when projecting another named view. Finish outstanding work before rebinding or releasing the layout, mesh, fields or any borrowed profile data. A projection only translates conditions on the same mesh. Transfer between different interface meshes requires a separate spatial mapping.
