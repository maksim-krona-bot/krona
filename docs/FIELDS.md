# Fields

`krona::fields` stores scalar, vector, and tensor fields in Kokkos memory. A field has a name, an entity count, a fixed component count, and a location tag. An **entity** is one cell, face, node, or custom array slot.

| Header | Main API | Purpose |
| --- | --- | --- |
| `krona/fields/fields_manager.hpp` | `FieldsManager<Exec>` | Owns named fields and queues allocations, fills, and host copies on one execution-space instance. |
| `krona/fields/field_storage.hpp` | `FieldStorage<T, Components, Exec, Layout>` | Owns one allocation in `Exec::memory_space` (usable with or without a manager). |
| `krona/fields/fields_view.hpp` | `FieldView<T, Components, Space, Layout>` | Non-owning kernel view passed by value. |
| `krona/fields/pack.hpp` | `pack(...)`, `field_pack(...)`, `ComponentPack` | Combines fields or components into one zero-copy pack. |
| `krona/fields/transfer.hpp` | `copy_to_dofs[_async]()`, `copy_from_dofs[_async]()` | Copies fields/packs to and from a flat cell-major DOF vector. No linalg dependency. |
| `krona/fields/component.hpp` | `ComponentDescriptor<T, Space>`, `descriptor_from_view()` | Low-level `{pointer, stride}` helper used by `pack.hpp` and `transfer.hpp`. |

This module does not depend on mesh classes and does not do MPI communication, halo exchanges, boundary-condition updates, or automatic resizing.

## Contents

- [1. Quick start](#1-quick-start)
- [2. Sizes and locations](#2-sizes-and-locations)
- [3. Register, fill, and find fields](#3-register-fill-and-find-fields)
- [4. Kernel access and layout](#4-kernel-access-and-layout)
- [5. Pack fields and components](#5-pack-fields-and-components)
- [6. Transfer to and from flat DOFs](#6-transfer-to-and-from-flat-dofs)
- [7. Host buffers and snapshots](#7-host-buffers-and-snapshots)
- [8. Async operations and fences](#8-async-operations-and-fences)
- [9. Lifetime and standalone storage](#9-lifetime-and-standalone-storage)

## 1. Quick start

```cpp
#include <krona/fields/fields_manager.hpp>
#include <krona/execution/utils.hpp>
#include <krona/mpi/runtime.hpp>
#include <krona/mpi/error.hpp>
#include <Kokkos_Core.hpp>
#include <cstddef>

int main(int argc, char** argv) {
    krona::mpi::Runtime runtime{argc, argv};
    return krona::mpi::guarded([&] {
        Kokkos::ScopeGuard kokkos{argc, argv};
        using namespace krona::fields;
        using Real = krona::StorageReal;
        using Exec = krona::execution::ExecutionSpace;
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Exec exec;

        // 8 owned cells + 2 MPI ghost cells = 10 total cells.
        FieldsManager<Exec> fields{
            {.own_cells = 8, .cells = 10, .faces = 14, .bfaces = 4, .nodes = 12}, exec};
        const auto density = fields.add_field_async<Real>(
            "density", FieldLocation::Cell, FieldInitialization::Uninitialized);
        const auto velocity = fields.add_field_async<Real, 3>(
            "velocity", FieldLocation::Cell, FieldInitialization::Uninitialized);

        auto initial = fields.create_host_buffer<Real>("density");
        for (std::size_t i = 0; i < initial.extent(0); ++i)
            initial(i) = Real{1};

        krona::execution::complete(exec, [&] {
            fields.copy_from_host_async<Real>("density", initial);
            fields.fill_field_async<Real, 3>("velocity", Real{0});
            Kokkos::parallel_for("update_owned_cells",
                Policy(exec, 0, fields.sizes().own_cells),
                KOKKOS_LAMBDA(std::size_t cell) {
                    density(cell) += Real{1};
                    velocity.x(cell) = density(cell);
                });
        }); // Waits for queued work, including if submission throws.

        auto snapshot = fields.copy_to_host_async<Real>("density");
        fields.fence(); // Safe to read snapshot on the host now.
        krona::mpi::require(snapshot(0) == Real{2}, "Unexpected owned value");
        krona::mpi::require(snapshot(9) == Real{1}, "Ghost slot was overwritten");
        return 0;
    });
}
```

The upload, fill, and kernel share `exec`, so they execute in order without intermediate fences. Ghost entries are plain array slots—filling them from other ranks is `krona::halo`'s job.

## 2. Sizes and locations

`FieldSizes` stores fixed local counts for this rank (all default to `0`) and requires `own_cells <= cells`.

| `FieldLocation` | Entity count | `host::MeshPart` source | Meaning |
| --- | --- | --- | --- |
| `OwnCell` | `own_cells` | `n_own` | Owned cells only. |
| `Cell` | `cells` | `n_cells` | Owned cells followed by MPI ghost cells. |
| `CellExtnd` | `cells + bfaces` | `n_cells + (n_faces - n_inner_faces)` | Cells plus one trailing slot per boundary face. |
| `Face` | `faces` | `n_faces` | All local faces (internal, partition, boundary). |
| `Node` | `nodes` | `n_nodes` | All local nodes. |
| `Custom` | Explicit count | — | Caller-defined length (e.g. scratch buffers). |

```text
CellExtnd: [ 0, own_cells ) [ own_cells, cells ) [ cells, cells + bfaces )
             owned cells       ghost cells         boundary-face slots
```

The manager only allocates the trailing `CellExtnd` slots; the caller defines their mapping and values. `cells + bfaces` is not overflow-checked, so ensure the sum fits in `std::size_t`.

## 3. Register, fill, and find fields

```cpp
auto pressure = fields.add_field_async<Real>("pressure", FieldLocation::Cell);
auto scratch  = fields.add_field_async<Real, 3>(
    "scratch", 64, FieldLocation::Custom, FieldInitialization::Uninitialized);
fields.fill_field_async("pressure", 0); // Converts 0 to the field's registered type.
```

Defaults: `T = StorageReal`, `Components = 1`, `Layout = Kokkos::LayoutLeft`, `initialization = FieldInitialization::Zero`.

- `Zero` queues a fill with `T{}` across **all** entities and components (including ghosts and boundary slots) and fences on throw. `Uninitialized` skips the fill.
- Names must be non-empty and unique per manager across all types. `Custom` requires an explicit count; other locations must match `FieldSizes`. Zero-sized fields are valid.
- Storage requires non-const, trivially copyable `T`, `Components > 0`, and `LayoutLeft` or `LayoutRight`. Byte-size overflow on `count * sizeof(T) * Components` is checked.
- `fill_field_async` takes `const std::type_identity_t<T>&`, so literals convert to `T` instead of deducing it.
- Adding fields never invalidates existing views. Fields cannot be removed or resized.

Resolve names **on the host** before launching kernels. Typed lookups require the exact registered **non-const** `T`, `Components`, and `Layout` (no conversions):

| Method | Result |
| --- | --- |
| `get_field_view<T, N, Layout>(name)` | Typed `FieldView` (read-only on `const` manager). Aborts via `mpi::fatal` on miss/mismatch. |
| `find_field<T, N, Layout>(name)` | `FieldStorage*`, or `nullptr` on miss/mismatch. |
| `get_field(name)` | `const AbstractField*` (`name()`, `location()`, `size()`, `component_count()`, `byte_size()`), or `nullptr`. |
| `has_field(name)` | `true` if registered. |
| `get_field_size(name)` | Entity count, or `0` for both missing and empty fields (use `has_field()` to tell them apart). |
| `sizes()` / `execution_space()` | Stored `FieldSizes` / reference to the manager's `Exec`. |

`byte_size()` includes any Kokkos layout padding and excludes host metadata.

## 4. Kernel access and layout

`FieldView<T, Components = 1, Space = execution::MemorySpace, Layout = Kokkos::LayoutLeft>` is a non-owning descriptor passed by value into kernels. Aliases: `ScalarView` (`1`), `VectorView` (`3`), `TensorView` (`9`).

`size()` counts **entities**, not scalars (`empty()` checks `size() == 0`; a default-constructed view is empty). Scalar fields wrap rank-1 Kokkos views (`T*`); multicomponent fields wrap rank-2 (`T*[Components]`).

| Access | Meaning |
| --- | --- |
| `v(i)`, `v[i]`, `v(i, 0)` | Scalar (`N = 1`). |
| `v(i, c)` | Component `c` in `[0, N)`. |
| `v.x(i)`, `v.y(i)`, `v.z(i)` | Vector (`N = 3`). |
| `v(i, row, col)` | Tensor (`N = 9`), row-major: `xx, xy, xz, yx, yy, yz, zx, zy, zz`. |
| `v.component(c)` | Unmanaged rank-1 Kokkos view/subview sharing the data. |
| `v.kokkos_view()` / `v.data()` | Underlying unmanaged `Kokkos::View` / base pointer. |

```text
LayoutLeft  (SoA, default):  [ x0 x1 x2 x3 | y0 y1 y2 y3 | z0 z1 z2 z3 ]  component stride = 1
LayoutRight (AoS):           [ x0 y0 z0 | x1 y1 z1 | x2 y2 z2 | x3 y3 z3 ] component stride = 3
```

Pass the same layout to creation and all typed lookup, copy, and fill calls. Tensor indexing stays row-major in both layouts. Do not assume `component(c)` is contiguous or dereference device `data()` on the CPU.

**Read-only views:** `const FieldView` only freezes the handle—the values stay writable unless `T` is `const`:

```cpp
const auto ro_1 = density.as_const();
const auto ro_2 = std::as_const(fields).get_field_view<Real>("density"); // from <utility>
```

Both share the same buffer with no copy. Mutable converts to read-only implicitly; the reverse is forbidden. Still pass non-const `T` when looking up through a `const` manager.

## 5. Pack fields and components

Include `<krona/fields/pack.hpp>`. `pack(...)` groups `FieldView`s, rank-1 Kokkos views, or existing `ComponentPack`s into one zero-copy descriptor, preserving each component's pointer and stride (SoA and AoS can be mixed):

```cpp
#include <krona/fields/pack.hpp>

const auto state = krona::fields::pack(density, velocity); // density, x, y, z
const auto reordered = krona::fields::pack(velocity.component(2), density.component(0));
const auto same = krona::fields::field_pack(velocity);     // equivalent to pack(velocity)
```

Passing an existing `ComponentPack` to `pack(...)` copies its descriptors. Internally, `ComponentPack` stores flat `PackSlot<I, ComponentDescriptor<T, Space>>` bases—no `std::tuple` payload on device.

All inputs must share one `memory_space` and use arithmetic scalar types (ignoring `const`). Scalar types, layouts, lengths, and constness may differ.

| Member / constant | Meaning |
| --- | --- |
| `components` | Compile-time total component count. |
| `size()` / `empty()` | Shortest input entity count / whether it is `0`. |
| `get<C>(i)` | Reference to component `C` with its exact type and constness. |
| `component<C>()` | Unmanaged rank-1 `LayoutStride` Kokkos view truncated to `size()`. |
| `operator()(i, c)` | Reference for **homogeneous** packs (read-only if any input is `const`); `std::common_type_t` value for **mixed** packs. |
| `homogeneous` / `writable` | Same scalar types (ignoring `const`) / runtime `operator()` returns a writable reference. |
| `as_const()` | Same buffers with every component `const`. |

With mixed types, write through `get<C>(i)` or `component<C>()`:

```cpp
const auto mixed = krona::fields::pack(samples_float, density, flags_int);
// Inside a kernel for i < mixed.size():
mixed.get<0>(i) = 1.5f;    // float&
mixed.get<1>(i) = Real{2}; // StorageReal&
mixed.get<2>(i) = 7;       // int&
```

- `pack(...)` runs on the host and checks non-empty inputs with `descriptor_from_view()` (non-null pointer, positive stride).
- Direct `ComponentPack{extent, descriptors...}` construction trusts your `extent`.
- Longer inputs are truncated to `size()`; any empty input makes the pack empty.
- Locations are not compared—ensure entity `i` means the same thing in every input. Avoid conflicting writes if components alias.

## 6. Transfer to and from flat DOFs

Include `<krona/fields/transfer.hpp>`. Moves data between a field (or pack, or rank-1 view) and a flat rank-1 DOF vector in **cell-major** order:

```text
pack(a, b, c), 2 cells  <-->  dofs = [ a(0), b(0), c(0),  a(1), b(1), c(1) ]
                                       index = cell * components + component
```

```cpp
const auto packed = krona::fields::pack(density, velocity);
// dofs.extent(0) == owned_cells * 4
krona::fields::copy_to_dofs_async(exec, packed.as_const(), dofs);
krona::fields::copy_from_dofs_async(exec, dofs, packed);
exec.fence("field/DOF transfers complete");
```

`copy_to_dofs` / `copy_from_dofs` are blocking wrappers that also call `exec.fence(...)` inside `mpi::guarded`.

- `dofs` must be a rank-1 arithmetic Kokkos view accessible from `exec` and valid per `descriptor_from_view()`.
- `dofs.extent(0)` must be an exact multiple of `Pack::components`. Only cells `[0, cells)` are copied (`packed.size() >= cells`); trailing ghost/boundary slots are preserved.
- Mixed scalar types convert directly to each destination element's exact type. Writing to `const` DOFs or unpacking into any `const` component is a compile-time error.
- Each call launches one kernel (`"fields/to_dofs"` / `"fields/from_dofs"`) with no allocation. Source and destination (and unpacked components) must not overlap.
- If `dofs` comes from a linear-algebra vector with its own access tracking, still commit that vector through its own API (`linalg` adapters do this automatically).

## 7. Host buffers and snapshots

On `FieldsManager`, all three keep the field's shape and layout:

- `create_host_buffer<T, N, Layout>(name)` — allocates an independent, **uninitialized** host mirror (even for `HostSpace` fields).
- `copy_to_host_async<T, N, Layout>(name)` — allocates a host mirror, queues a copy, and fences on throw. Wait with `fields.fence()` before reading.
- `copy_from_host_async<T, N, Layout>(name, source)` — queues an upload from a host-accessible Kokkos view with matching rank, extents, and `non_const_value_type` (so `const T` views work). No conversion. Keep `source` alive and unchanged until completion.

To reuse a buffer across repeated downloads:

```cpp
auto reusable = fields.create_host_buffer<Real>("density");
Kokkos::deep_copy(fields.execution_space(), reusable, density.kokkos_view());
fields.fence();
```

## 8. Async operations and fences

Field creation, fills, and host transfers do **not** fence before returning. Operations on the same execution-space instance stay ordered; call `fields.fence()` (or `exec.fence()`) before reading on the host or switching instances.

| Call | Queues work? | Fences? |
| --- | --- | --- |
| `FieldsManager(...)` / `FieldStorage(...)` | No | No |
| `add_field_async(..., Zero)` | Yes (`T{}` fill) | Only on throw |
| `add_field_async(..., Uninitialized)` / `create_host_buffer(...)` | No | No |
| `fill_field_async(...)` / `FieldStorage::fill_async(...)` | Yes | No |
| `copy_to_host_async(...)` | Yes | Only on throw |
| `copy_from_host_async(...)` | Yes | No |
| Lookups, metadata, `view()`, `as_const()`, `component()`, `pack()` | No | No |
| `copy_to_dofs_async()` / `copy_from_dofs_async()` | Yes (1 kernel) | No |
| `copy_to_dofs()` / `copy_from_dofs()` | Yes (1 kernel) | **Yes** (`exec.fence()`) |
| `FieldsManager::fence()` | No | **Yes** (manager's `exec`) |

Never rely on CPU backends or empty fields finishing synchronously.

## 9. Lifetime and standalone storage

- `FieldsManager` and `FieldStorage` are non-copyable and non-movable. Destruction does not wait for active kernels.
- All views, packs, and `kokkos_view()` handles are non-owning. Keep their owner alive until every user finishes.
- `FieldStorage::view()` deletes its rvalue overloads (`&&`) to block dangling views from temporaries.

Use `FieldStorage` directly when you do not need name lookup:

```cpp
FieldStorage<Real, 3, Exec> standalone{"standalone", 64, FieldLocation::Custom, exec};
const auto values = standalone.view(); // Uninitialized until written.
krona::execution::complete(exec, [&] {
    standalone.fill_async(exec, Real{0});
});
```

It always allocates with `Kokkos::WithoutInitializing` using `name` as the Kokkos label; `location` is metadata only. Use `std::as_const(standalone).view()` for read-only access and `standalone.create_host_buffer()` for an independent host buffer.
