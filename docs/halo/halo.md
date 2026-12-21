# Halo Exchange

`krona::halo::Exchange<T = StorageReal, Exec = execution::ExecutionSpace>` updates registered **ghost-cell values** from their owning MPI ranks. It uses precomputed cell send/receive maps, packs all registered scalar components into one message per neighbor, and reuses its buffers across steps.

Header: `krona/halo/exchange.hpp`. It does not discover neighbors, build halos, apply boundary conditions, or look up field names.

## Contents

- [1. Quick start](#1-quick-start)
- [2. Constructor and input maps](#2-constructor-and-input-maps)
- [3. Registering fields and components](#3-registering-fields-and-components)
- [4. Matching neighbors](#4-matching-neighbors)
- [5. Exchange lifecycle and async overlap](#5-exchange-lifecycle-and-async-overlap)
- [6. CPU/GPU transfer modes](#6-cpugpu-transfer-modes)
- [7. Limits and lifetime](#7-limits-and-lifetime)

## 1. Quick start

Register fields once, call `prepare()` once, then call `exchange()` on every step:

```cpp
#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/fields/fields_manager.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/execution/utils.hpp>
#include <krona/mpi/runtime.hpp>
#include <krona/mpi/error.hpp>
#include <Kokkos_Core.hpp>
#include <cstddef>

int main(int argc, char** argv) {
    krona::mpi::Runtime runtime{argc, argv};
    return krona::mpi::guarded([&] {
        Kokkos::ScopeGuard kokkos{argc, argv};
        namespace fields = krona::fields;
        namespace device = krona::mesh::device;
        using Real = krona::StorageReal;
        using Exec = krona::execution::ExecutionSpace;
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Exec exec;
        const auto comm = krona::mpi::CommView::world();

        const auto host_mesh = krona::io::solver_mesh::import_mesh_hdf5("mesh.h5", comm);
        device::MeshStorage<Exec> mesh{host_mesh, {.data = device::MeshData::Halo}, exec};
        const auto owned = static_cast<std::size_t>(host_mesh.n_own);
        const auto cells = static_cast<std::size_t>(host_mesh.n_cells);
        const int rank = comm.rank();

        fields::FieldsManager<Exec> state{{.own_cells = owned, .cells = cells}, exec};
        const auto density = state.add_field_async<Real>(
            "density", fields::FieldLocation::Cell, fields::FieldInitialization::Uninitialized);
        const auto velocity = state.add_field_async<Real, 3, Kokkos::LayoutRight>(
            "velocity", fields::FieldLocation::Cell, fields::FieldInitialization::Uninitialized);

        // Tag 910 must be unique to this exchange group on comm.
        krona::halo::Exchange<Real, Exec> halo{mesh.view(), mesh.halo_plan(), comm, 910, exec};
        halo.add_field(density);  // 1 component
        halo.add_field(velocity); // 3 components: x, y, z
        halo.prepare();           // Validates maps, allocates buffers, closes registration.

        for (int step = 0; step < 3; ++step) {
            krona::execution::complete(exec, [&] {
                Kokkos::parallel_for("set_local_state", Policy(exec, 0, cells),
                    KOKKOS_LAMBDA(std::size_t cell) {
                        const Real value = cell < owned
                            ? static_cast<Real>(rank + step + 1) : Real{-1};
                        density(cell) = value;
                        for (int c = 0; c < 3; ++c) velocity(cell, c) = value;
                    });
                halo.exchange(); // Completes MPI and ghost updates.
            });
        }
        return 0;
    });
}
```

When producer kernels and `halo` share `exec`, no fence is needed before `start()` / `exchange()`. Declare fields and mesh storage before the exchanger so they outlive it. See [FIELDS](../fields/fields.md) and [MESH-DEVICE](../mesh/mesh-device.md).

## 2. Constructor and input maps

```cpp
Exchange(mesh_view, host_plan, comm, tag, exec, transfer = Transfer::HostStaged);
```

| Input | Requirements |
| --- | --- |
| `mesh_view` | `mesh::device::MeshView<Exec::memory_space>` built with `MeshData::Halo` (only `n_own`, `n_cells`, and the two halo maps are needed). |
| `mesh_view.halo.send_owned_local` | Owned cell indices to send; every entry in `[0, n_own)`. |
| `mesh_view.halo.recv_ghost_local` | Ghost cell indices to overwrite; every entry in `[n_own, n_cells)`, **no duplicates** (avoids races during unpack). |
| `host_plan` | `mesh::host::HaloPlanView` with unique valid neighbor ranks and `send_offsets` / `recv_offsets`. |
| `comm`, `tag` | Active communicator matching `host_plan` ranks, and a tag in `[0, MPI_TAG_UB]` reserved for this group. |
| `exec` | Execution-space instance for setup copies, pack/unpack kernels, and staging. Kokkos and MPI must be active. |

Pass `view()` and `halo_plan()` from the **same** `MeshStorage`. The constructor copies neighbor ranks and offsets, so `host_plan` does not need to stay alive—only the borrowed device maps do.

- Offsets count **cells** (not scalars or bytes). Each offset array has `n_neighbors + 1` nondecreasing entries from `0` to the map length (or empty when there are no neighbors and the map is empty).
- For each pair of neighbors, the sender's slice and receiver's slice must list the same global cells in the same order. Their offsets and local cell indices may differ.
- `prepare()` checks all map bounds, allocates reusable buffers, uploads metadata, and fences `exec`. Ranks call it independently—even with zero neighbors—and must register at least one component first.

## 3. Registering fields and components

All components in one exchanger share one non-const scalar type `T` with an `mpi::datatype<T>()` mapping (for example `float`, `double`, or integer types). There is no mixed-type conversion or serialization.

| Method | Accepted input |
| --- | --- |
| `add_field(view)` | Mutable `fields::FieldView<T, N, Space, Layout>`; registers components `0..N-1`. |
| `add_component(view)` | Mutable rank-1 Kokkos view of exact type `T` (unit-stride or strided). |
| `add_pack(pack)` | Homogeneous, mutable `fields::ComponentPack` of type `T`, in pack order. |

All inputs must be accessible from `Exec` and have at least `n_cells` entries using local cell indexing:

- `FieldLocation::Cell` is standard. `CellExtnd` also works; boundary slots past `n_cells` are untouched.
- `OwnCell` is too short when ghosts exist. Location tags are ignored—registering face/node fields still applies cell maps.
- SoA, AoS, and strided views can be mixed freely. When every component has stride `1`, packing uses a unit-stride kernel fast path.

Inside each neighbor's message, values are always packed in **SoA order** (grouped by component, regardless of source layout):

```text
For density + velocity on 2 cells (a, b):
message = [ rho(a), rho(b),  x(a), x(b),  y(a), y(b),  z(a), z(b) ]
offset  = segment.offset * width + c * segment.count + (i - segment.offset)
```

To exchange only selected components, use a separate exchanger with its own tag:

```cpp
krona::halo::Exchange<Real, Exec> xz{mesh.view(), mesh.halo_plan(), comm, 911, exec};
xz.add_component(velocity.component(0)); // x
xz.add_component(velocity.component(2)); // z
xz.prepare();
xz.exchange(); // Ghost y values stay untouched.
```

Registration stores pointers and strides without copying data or taking ownership. Do not register the same nonempty component pointer twice or alias overlapping memory across registered components (only exact base-pointer duplicates are caught).

Call `component_count()` for the total number of scalar components. Once `prepare()` runs, registration is closed permanently—create a new exchanger to change components, maps, tag, or transfer mode.

## 4. Matching neighbors

`prepare()` does **no** remote handshake. For every communicating pair, the caller must ensure:

- Identical component order and scalar type `T` (field names are never sent).
- Matching cell order and payload sizes in the peer maps.
- Matching communicator, tag, and exchange round.

For different scalar types, use separate exchangers with distinct tags. Because the exchanger uses point-to-point MPI with no global barrier, only matching neighbors need to participate in a round; one-way sends, empty slices, and isolated ranks all work.

Two exchange groups may overlap only if their tags are distinct and their incoming ghost writes do not overlap.

## 5. Exchange lifecycle and async overlap

```text
Idle  --start()-->  Communicating  --finish_async()-->  Unpacking  --wait()-->  Idle
                                   (or straight to Idle if recv is empty)
```

1. **`start()`** — posts `MPI_Irecv` first, packs owned cells into a private send buffer (plus D2H staging if needed), fences `exec` so MPI sees the finished buffer, and posts `MPI_Isend`.
2. **`finish_async()`** — **blocks in `MPI_Waitall`** for both sends and receives, then queues optional H2D staging and the unpack kernel on `exec`.
3. **`wait()`** — finishes any active MPI step and fences `exec` if unpacking is pending. No-op when `Idle`.
4. **`exchange()`** — convenience wrapper for `start(); wait();`.

**Important:** `start()` is not fully nonblocking (it fences packing/staging before `MPI_Isend`), and `finish_async()` still blocks on MPI. Only the incoming upload/unpack after `finish_async()` runs asynchronously on `exec`.

```cpp
halo.start();
// Queue owned-only work here; incoming ghosts are not ready yet.
halo.finish_async(); // Blocks for MPI, then queues ghost unpack on exec.
// Queue ghost-consuming kernels on halo.execution_space() here (no host wait needed).
halo.wait();
```

Key rules:

- Owned values are copied into the private send buffer during `start()`, so you can modify owned cells as soon as `start()` returns.
- Only registered components and mapped ghost indices are overwritten (assigned, not accumulated).
- Producers on **another** execution-space instance must finish before `start()`. Consumers on another instance must wait for `halo.wait()`.
- `wait()` / `exchange()` are not general fences—when no receive unpack is pending, `wait()` skips fencing `exec`.
- Calling `start()` while `Communicating` or calling `finish_async()` when not `Communicating` is an error. Calling `start()` while `Unpacking` automatically calls `wait()` first.
- `pending()` checks local state only (`Idle` vs active). It does not poll MPI or test device completion.

## 6. CPU/GPU transfer modes

| `Transfer` | How MPI buffers are handled |
| --- | --- |
| `HostStaged` (default) | Always passes host buffers to MPI. Uses pinned host staging (`CudaHostPinnedSpace` / `HIPHostPinnedSpace`) on CUDA/HIP, or regular `HostSpace` on other non-host spaces. |
| `DeviceDirect` | Passes the packed `Exec::memory_space` buffers directly to MPI. Requires GPU-aware MPI (not auto-detected). Still packs and fences before `MPI_Isend`. |

When `Exec::memory_space` is `Kokkos::HostSpace`, both modes pass the packed host buffers directly with no extra staging copy. Note that `DeviceDirect` does not send user field allocations straight to MPI—it only skips staging of the packed buffers.

## 7. Limits and lifetime

- **Counts:** for each neighbor, `cell_count * component_count()` must fit in an MPI-3 `int` for both send and receive (total neighbor count must also fit `INT_MAX / 2`). Split wide component groups across multiple exchangers; there is no automatic chunking.
- **No copy/move:** `Exchange` is non-copyable and non-movable.
- **Destructor:** calls `wait()` if `pending()`, so it may block and requires dependencies and MPI/Kokkos runtimes to still be alive. Prefer explicit `wait()` and destroy the exchanger before fields, mesh storage, and runtimes.
- **Fixed bindings:** keep registered field buffers, borrowed mesh maps, and the communicator alive and unmodified. Adding unrelated fields to a `FieldsManager` is fine, but does not add them to a prepared exchanger.
