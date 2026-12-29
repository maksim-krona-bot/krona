# Volume sources and integrated face fluxes

`krona::transport::balance::SourceOperator` adds a volumetric source term to an existing finite-volume RHS or residual: for each owned cell $i$, it adds $s_i V_i$, where $s_i$ is the source density per unit volume and $V_i$ is the cell volume from the mesh.

Include `<krona/transport/balance/source.hpp>` and link `krona::transport_balance`. It depends only on Kokkos views and works with or without Trilinos.

The [assembly views](transport-assembly.md) let the same operators contribute to separate equations or to a larger coupled system. For an increment solve use $A\,\delta q=R$, with $A=-\partial R/\partial q$ and $R=VS-\sum_f Q_f-V\dot m$. Each $Q_f$ is an integrated outward flux and $\dot m$ is an optional rate per unit volume.

## Contents

- [1. Quick start](#1-quick-start)
- [2. Source providers](#2-source-providers)
- [3. Use with a system or solver](#3-use-with-a-system-or-solver)
- [4. Source and face Jacobians](#4-source-and-face-jacobians)
- [5. Completion and diagnostics](#5-completion-and-diagnostics)

## 1. Quick start

Construct `SourceOperator<Exec, Real>` from a device mesh view with `MeshData::CellGeometry` and the execution instance shared with your assembly status. The operator borrows `cell_volume`, updates only owned cells `[0, n_own)`, and needs no halo exchange or boundary samples.

```cpp
#include <krona/transport/balance/source.hpp>

namespace bal = krona::transport::balance;
using Exec = krona::execution::ExecutionSpace;
using Real = krona::ComputeReal;
using Space = typename Exec::memory_space;

bal::SourceOperator<Exec, Real> sources(m, exec);
bal::AssemblyStatus<Exec> status(exec);
Kokkos::View<Real*, Space> residual("residual", static_cast<std::size_t>(m.sizes.n_own));
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
sources.add_async(residual, status, bal::UniformSource<Real>{Real{3}});
(void)status.check();
```

`output` must be a writable rank-1 floating-point Kokkos view accessible from `Exec` with at least `n_own` entries (strided views are supported). `add_async()` increments existing entries — initialize the target once before the batch.

## 2. Source providers

| Provider | What it returns |
| --- | --- |
| `UniformSource<Real>{s}` | Constant source density `s` for every owned cell (default `0`). |
| `CellSource{values}` | `values(cell)` from an accessible rank-1 Kokkos view with at least `n_own` entries. |
| Custom functor | Device-callable `operator()(std::size_t cell) const`. An optional `validate<Exec>(count)` checks borrowed inputs on the host. |

Pass the source density directly. `SourceOperator` multiplies by cell volume once.

### From an existing field

```cpp
const auto from_field = bal::CellSource{source_field.view().component(0)};
sources.add_async(residual, status, from_field);
```

### Space- or time-dependent source

Define the functor at namespace scope and capture the cell coordinates and evaluation time.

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

For a CSR system or one component of a BSR system, pass `target.rhs` from `krona::transport::assembly::make_system_view()`. `add_async` updates only the RHS. For a combined batch use `krona::transport::scalar::AssemblyStatus<Exec>`, which registers both scalar and balance diagnostics.

```cpp
status.begin_async();
diffusion.add_system_async(target, boundary, status, law);
sources.add_async(target.rhs, status, source);
(void)status.check();
matrix.commit();
rhs.commit();
```

With [solvers::scalar::Solver](../solvers/solver-scalar.md), pass your provider as the last argument to `solve_steady(boundary, flux, law, source)` or `advance(boundary, flux, law, mass, source)`. The solver evaluates it once when assembling the base RHS (using `next_time()` for transient steps and `0` for steady solves).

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

### Scalar sources that depend on the unknown

When you solve for a change $\delta q$, evaluate the source and its slope at the same $q$. Return both in `LinearizedSource<Real>`. For example, the source $S=4-q^2$ has slope $-2q$.

```cpp
struct Reaction {
    Field q; // A scalar field view on the device.

    KOKKOS_INLINE_FUNCTION bal::LinearizedSource<Real> operator()(std::size_t cell) const {
        const Real x = q(cell);
        return {4 - x*x, -2*x};
    }
};

sources.add_linearized_async(target, status, Reaction{q});
```

Here `target` is a scalar `SystemView`. Each owned cell calls the provider once. The operator adds $VS$ to `target.rhs` and $-V\,dS/dq$ to the diagonal. A zero slope makes the source explicit. Keep the input field separate from both outputs. The same storage checks and diagnostic batch apply as for `add_async`.

These signs apply to $A\,\delta q=R$. For a full-field solve the right-hand side would also need the term $-Vq\,dS/dq$. The [nonlinear scalar solver](../solvers/solver-scalar.md#5-nonlinear-updates) handles the increment form.

## 4. Source and face Jacobians

For a local source pass a device provider returning `krona::math::StaticMatrix<Real, Rows, Columns>` to `sources.add_jacobian_async(target, status, derivative)`. Entry `(r, c)` of the returned matrix is the derivative of source density `r` with respect to variable `c`. The operator multiplies by `-V` and adds it to the selected region of each owned diagonal block. For example, the exchange law `S = (2(y-x), 2(x-y))` gives a diagonal contribution of `V * [[2, -2], [-2, 2]]`. Both the exchange and its derivative conserve the sum of the two equations.

Include `<krona/transport/balance/flux_residual.hpp>` for an already integrated face field and `<krona/transport/balance/flux_jacobian.hpp>` for the derivative. Both operations use grouped `FaceCells` and complete `CellFaces` incidence rows.

```cpp
status.begin_async();
bal::add_flux_residual_async(mesh, connectivity, residual, flux, status);
bal::add_flux_jacobian_async(mesh, connectivity, target, status, derivative);
(void)status.check();
```

`flux(face)` is positive out of the owner. The rank-one residual has one entry per owned cell. Pass an optional `rate(cell)` provider after `status` to subtract `V * rate`. The provider of face derivatives returns `bal::FaceJacobian<Real, Rows, Columns>` with the partial derivatives of the same integrated flux, including face area. For multiple flux equations, submit a residual view for each equation. A single block submission can update all the derivative rows.

| Row | Residual | Owner column | Neighbour column |
| --- | --- | --- | --- |
| Owner | `-Q` | `+dQ/dq_owner` | `+dQ/dq_neighbour` |
| Local neighbour | `+Q` | `-dQ/dq_owner` | `-dQ/dq_neighbour` |
| Boundary owner | `-Q` | Full derivative of the boundary closure | Unused |

Only the owner row is local at an MPI interface. Supply consistent ghost states and use the local owner orientation on both ranks. Internal faces are evaluated once per incident row. Use a pure provider or a rank-one view of precomputed derivatives. Repeated faces add to the same matrix entry. The two-cell stencil holds any wider reconstruction dependence fixed unless the caller supplies additional matrix contributions.

Source and flux derivatives must refer to the residual state and the same variable ordering. The caller provides any derivative of the optional rate separately. For an absolute-state solve, the solver must also shift the RHS consistently with the chosen linearization.

## 5. Completion and diagnostics

The standalone `bal::AssemblyStatus` registers `bal::DiagnosticGroup`. Include this group in a custom `diagnostics::Status` alongside the groups of the other operators in the batch. The same execution instance orders all submissions.

- `SourceOperator(...)` validates cell geometry and the volume view on the host.
- Submissions check the shapes of borrowed views and invoke optional provider hooks before launching kernels.
- `status.check()` fences the execution instance and reports nonfinite samples, invalid volumes, invalid matrix entries or unrepresentable sums. Earlier contributions can remain in a failed batch.
- Keep mesh, provider inputs, output views and entry maps alive until the batch completes.
