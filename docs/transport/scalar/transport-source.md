# Scalar volume source operator

`krona::transport::scalar::SourceOperator` adds a volumetric source term to an existing finite-volume RHS or residual: for each owned cell $i$, it adds $s_i V_i$, where $s_i$ is the source density per unit volume and $V_i$ is the cell volume from the mesh.

Include `<krona/transport/scalar/source.hpp>` and link `krona::transport_scalar`. It depends only on Kokkos views and works with or without Trilinos.

## Contents

- [1. Quick start](#1-quick-start)
- [2. Source providers](#2-source-providers)
- [3. Use with a system or solver](#3-use-with-a-system-or-solver)
- [4. Completion and diagnostics](#4-completion-and-diagnostics)

## 1. Quick start

Construct `SourceOperator<Exec, Real>` from a device mesh view with `MeshData::CellGeometry` and the execution instance shared with your assembly status. The operator borrows `cell_volume`, updates only owned cells `[0, n_own)`, and needs no halo exchange or boundary samples.

```cpp
#include <krona/transport/scalar/source.hpp>

namespace ts = krona::transport::scalar;
using Exec = krona::execution::ExecutionSpace;
using Real = krona::ComputeReal;
using Space = typename Exec::memory_space;

ts::SourceOperator<Exec, Real> sources(m, exec);
ts::AssemblyStatus<Exec> status(exec);
Kokkos::View<Real*, Space> residual("residual", static_cast<std::size_t>(m.sizes.n_own));
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
sources.add_async(residual, status, ts::UniformSource<Real>{Real{3}});
(void)status.check();
```

`output` must be a writable rank-1 floating-point Kokkos view accessible from `Exec` with at least `n_own` entries (strided views are supported). `add_async()` increments existing entries — initialize the target once before the batch.

## 2. Source providers

| Provider | What it returns |
| --- | --- |
| `UniformSource<Real>{s}` | Constant source density `s` for every owned cell (default `0`). |
| `CellSource{values}` | `values(cell)` from an accessible rank-1 Kokkos view with at least `n_own` entries. |
| Custom functor | Device-callable `operator()(std::size_t cell) const`. Storage and validation are up to the caller. |

Pass the source density directly; `SourceOperator` multiplies by cell volume once.

### From an existing field

```cpp
const auto from_field = ts::CellSource{source_field.view().component(0)};
sources.add_async(residual, status, from_field);
```

### Space- or time-dependent source

Define the functor at namespace scope and capture the cell coordinates and evaluation time:

```cpp
template<class XView, class Real>
struct SourceAtTime {
    XView x;
    Real time;
    Real amplitude;

    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t cell) const {
        return amplitude * (Real{1} + static_cast<Real>(x(cell))) * Kokkos::exp(-time);
    }
};

const auto source = SourceAtTime{m.geometry.cell_centroid_x, time, Real{0.1}};
sources.add_async(residual, status, source);
```

## 3. Use with a system or solver

For a CSR system or one component of a BSR system, pass `target.rhs` from `transport::scalar::make_system_view()`. The source updates only the RHS; put any implicit source linearization in your matrix assembly.

```cpp
status.begin_async();
diffusion.add_system_async(target, boundary, status, law);
sources.add_async(target.rhs, status, source);
(void)status.check();
matrix.commit();
rhs.commit();
```

With [solvers::scalar::Solver](../../solvers/solver-scalar.md), pass your provider as the last argument to `solve_steady(boundary, flux, law, source)` or `advance(boundary, flux, law, mass, source)`. The solver evaluates it once when assembling the base RHS (using `next_time()` for transient steps and `0` for steady solves).

In `krona_scalar_transport`, set `[scalars.<field>.source].value` for a uniform source. Use the C++ solver interface above for a custom source provider.

### Several equations in one cell pass

Use `fields::pack` to select independent RHS or residual views. A provider returns an indexable value with one entry per selected component, such as `Kokkos::Array<Real, 2>` or `math::Vector3<Real>`.

```cpp
const auto outputs = krona::fields::pack(first.rhs, second.rhs);
status.begin_async();
sources.add_components_async(outputs, status, rates);
(void)status.check();
```

The kernel evaluates `rates(cell)` once per owned cell. It checks each sum in its own storage precision before writing any component for that cell. The views may have different strides and floating-point types. Keep them disjoint, including from the provider inputs. The pack borrows storage and uses the shortest component extent. Extra entries beyond the owned prefix remain unchanged.

For an already integrated face quantity, see the [flux residual](../transport-incompressible.md#scalar-and-block-assembly). Its optional cell rate enters with a minus sign.

## 4. Completion and diagnostics

- `SourceOperator(...)` validates `CellGeometry` and the owned `cell_volume` view on the host; it launches no kernels.
- `add_async()` validates the output and built-in provider views, then queues the kernel on `exec` without a fence.
- `status.check()` fences `exec` and aborts via `mpi::require` if any source density is nonfinite, any owned cell volume is nonpositive/nonfinite, or any contribution overflows or becomes nonfinite.
- Keep the mesh, provider inputs, and output alive until `status.check()` completes.