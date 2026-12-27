# Transient transport term

`krona::transport::transient::TransientOperator` adds the implicit time derivative of a scalar or multi-component field on owned cells to a linear system or a matrix-free residual. You supply the derivative weights, the cell multiplier at the new time level, and the accepted history.

Include `<krona/transport/transient/operator.hpp>` (and `<krona/transport/transient/accepted_history.hpp>` for managed history buffers).

## Contents

- [1. Equation and signs](#1-equation-and-signs)
- [2. Objects and ownership](#2-objects-and-ownership)
- [3. Mass providers](#3-mass-providers)
- [4. History and time weights](#4-history-and-time-weights)
- [5. Quick start: assemble, solve, and accept steps](#5-quick-start-assemble-solve-and-accept-steps)
- [6. Residual and correction equations](#6-residual-and-correction-equations)
- [7. Multi-component (BSR) systems](#7-multi-component-bsr-systems)
- [8. Completion and diagnostics](#8-completion-and-diagnostics)

## 1. Equation and signs

For each owned cell $i$ and each component, the operator discretizes the **integrated conservative derivative**

$$\frac{d(m_i q_i)}{dt} \approx w_0 m_i^{n+1} q_i^{n+1} + \sum_{j=1}^{N} w_j m_i^{n+1-j} q_i^{n+1-j}.$$

- For scalar transport, $m_i = \rho_i V_i$ (integrated cell mass).
- For a conservative multi-component state on a fixed mesh, $m_i = V_i$ (cell volume).

Using the shared residual convention $r = b - Aq$, assembly adds:

$$A_{ii} \mathrel{+}= w_0 m_i^{n+1} I, \qquad b_i \mathrel{+}= -\sum_{j=1}^{N} w_j m_i^{n+1-j} q_i^{n+1-j}.$$

The operator does not multiply by cell volume or divide by `dt` again — `m` already includes volume, and `w` already includes `1 / dt`. The current multiplier $m^{n+1}$ is frozen during linearization (no $\partial m / \partial q$ term).

## 2. Objects and ownership

| Object | Role |
| --- | --- |
| `TransientOperator<Exec, Real, Components>` | Stores only `owned` count and `exec`; adds diagonal, system, or residual terms on `[0, owned)`. |
| `UniformMass<Real>`, `CellMass<View>`, `DensityVolumeMass<Volumes, Density>` | Built-in cell multiplier providers. |
| `TimeLevel{mass, field}` / `time_history(...)` | Non-owning descriptors pairing accepted fields with their multipliers, newest first. |
| `AcceptedHistory<Scalar, Exec, MassScalar, Components>` | Optional ring of 1 or 2 owned-cell snapshot buffers (with optional per-layer multiplier buffers). |
| `DiagnosticGroup` / `AssemblyStatus<Exec>` | Error flags (`BadMass`, `BadState`, `BadSystem`) checked through `mpi::require`. |

`TransientOperator` needs no mesh plan, communicator, halo exchange, or boundary manager because it reads only owned cells.

## 3. Mass providers

Every provider must return a finite, strictly positive multiplier for each owned cell in the operator's `Real`.

| Provider | What it returns |
| --- | --- |
| `UniformMass<Real>{value}` | Constant integrated multiplier for every cell (default `1`). |
| `CellMass{view}` | `view(cell)` from a rank-1 view covering `owned` cells. |
| `DensityVolumeMass{volumes, density}` | `rho * V` computed in the operator's `Real` (`density` is a scalar or a rank-1 view). |
| Custom functor | Device-callable `mass(cell)` returning the integrated coefficient. Validation is up to the caller. |

`DensityVolumeMass` converts both `rho` and `V` to the operator's `Real` **before** multiplying, avoiding premature float overflow/underflow when using mixed precision. A standalone `mass(cell)` defaults to `ComputeReal`; call `mass.template operator()<R>(cell)` to specify `R`.

Custom capacity example (define at namespace scope):

```cpp
template<class Volumes>
struct CapacityMass {
    Volumes volumes;
    ComputeReal capacity;
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const
    { return capacity * volumes(cell); }
};
```

## 4. History and time weights

### Unmanaged history: `time_history()`

`TimeLevel{mass, field}` pairs an accepted field (strided rank-1 view, `FieldView`, or `ComponentPack`) with its multiplier from the **same** time level. Pass levels to `time_history()` newest first:

```cpp
const auto history = tt::time_history(
    tt::TimeLevel{mass_n, q_n},       // Last accepted step t_n.
    tt::TimeLevel{mass_nm1, q_nm1});  // Earlier step t_(n-1) for BDF2.
```

`time_history()` does **not** copy data. Keep accepted fields and multipliers unchanged across assembly, solves, and outer iterations, and use distinct buffers when density changes between steps.

### Managed history: `AcceptedHistory`

`AcceptedHistory` owns 1 or 2 owned-cell snapshot buffers (`layers` defaults to `2`). Record the initial state before the first solve, and call `accept_step_async()` after each accepted step.

| Case | Declaration | Record a step | Read `N` layers (newest first) |
| --- | --- | --- | --- |
| Shared time-independent multiplier | `AcceptedHistory<Scalar, Exec, void, Components>` | `accept_step_async(field)` | `history<N>(mass)` |
| Per-step multiplier | `AcceptedHistory<Scalar, Exec, MassScalar, Components>` | `accept_step_async(field, mass_view)` | `history<N>()` |

- Field component types must match `Scalar`, and `mass_view` must have element type `MassScalar`.
- `size()` reports how many layers have been recorded (1 or 2).
- `history<N>()` borrows reusable slots — finish queued consumers before calling `accept_step_async()` again.

### Derivative weights (`numerics/time`)

| Factory | History layers | Weights `w` |
| --- | --- | --- |
| `BackwardEuler{}.coefficients(dt)` | 1 (`n`) | `[1, -1] / dt` |
| `Bdf2{}.coefficients(dt)` | 2 (`n`, `n-1`) | `[3/2, -2, 1/2] / dt` (constant step) |
| `Bdf2{}.coefficients(dt, previous_dt)` | 2 (`n`, `n-1`) | Variable-step BDF2 (`previous_dt = t_n - t_(n-1)`) |

`w[0]` multiplies level `n+1`, `w[1]` multiplies level `n`, and so on. BDF2 has no automatic startup: run one Backward Euler step first. Custom `numerics::time::Derivative<C, N>` types must have `N` matching `History::size` at compile time, finite weights in `Real`, and `w[0] > 0`. See [NUMERICS-TIME.md](../numerics/numerics-time.md).

## 5. Quick start: assemble, solve, and accept steps

This loop advances `phi = 2` with unit density and a constant source `1` ($d(V\phi)/dt = V$), using Backward Euler for step 1 and variable-step BDF2 thereafter:

```cpp
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/transport/transient/accepted_history.hpp>
#include <krona/transport/transient/operator.hpp>

using namespace krona;
namespace bal = transport::balance;
namespace tt = transport::transient;
namespace nt = numerics::time;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;

const auto owned = static_cast<std::size_t>(m.sizes.n_own);
tt::TransientOperator<Exec, Real> temporal(owned, exec);
bal::SourceOperator<Exec, Real> sources(m, exec);
diagnostics::Status<Exec, bal::DiagnosticGroup, tt::DiagnosticGroup> status(exec);
const auto mass = tt::CellMass{m.geometry.cell_volume};

Kokkos::View<StorageReal*, Space> q_new("candidate", owned);
Kokkos::deep_copy(exec, q_new, StorageReal{2});
tt::AcceptedHistory<StorageReal, Exec> accepted(owned, exec);
accepted.accept_step_async(q_new);

linalg::FaceAssemblyPlan<Exec> assembly(host, comm, exec);
linalg::CsrMatrix<SolverReal, Exec> matrix(assembly.pattern());
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution()), x(matrix.distribution());
linalg::SolverOptions linear_options;
linear_options.preconditioner = "RELAXATION";
linalg::Solver<decltype(matrix)> linear(matrix, linear_options);
Real previous_dt = 0;

for (int step = 0; step < 10; ++step) {
    const Real dt = static_cast<Real>(0.01);
    const auto target = transport::assembly::make_system_view(matrix, rhs, assembly, exec);
    Kokkos::deep_copy(exec, target.values, SolverReal{0});
    Kokkos::deep_copy(exec, target.rhs, SolverReal{0});

    status.begin_async();
    if (accepted.size() == 1)
        temporal.add_system_async(target, status, nt::BackwardEuler{}.coefficients(dt),
                                  mass, accepted.history<1>(mass));
    else
        temporal.add_system_async(target, status, nt::Bdf2{}.coefficients(dt, previous_dt),
                                  mass, accepted.history<2>(mass));
    sources.add_async(target.rhs, status, bal::UniformSource<Real>{1});
    // Add spatial terms here.
    (void)status.check();
    matrix.commit();
    rhs.commit();

    x.copy_from_component(q_new, exec);
    const auto result = linear.solve(rhs, x);
    if (!result.converged) break;
    x.copy_to_component(q_new, exec);

    accepted.accept_step_async(q_new);
    previous_dt = dt;
}
exec.fence("accepted time layers ready");
```

The time term uses only `target.entries.diagonal`. If you retry a step with a different `dt`, recompute the weights and reassemble.

## 6. Residual and correction equations

### Matrix-free residual

Given a candidate `q_new` and unchanged accepted history:

```cpp
const auto derivative = nt::BackwardEuler{}.coefficients(dt);
const auto history = accepted.history<1>(mass);
Kokkos::View<Real*, Space> residual("time residual", owned);
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
temporal.add_residual_async(q_new, residual, status, derivative, mass, history);
(void)status.check();
```

For Backward Euler, this adds $(m_i^n q_i^n - m_i^{n+1} q_i^{n+1}) / \Delta t$. Input and history views must not overlap the output (runtime checks catch equal starting pointers; avoid partial/strided aliases).

### Correction equation ($\Delta q$) and pseudo-time

For $q^{n+1} = q_{\mathrm{iter}} + \Delta q$, add the diagonal with `add_jacobian_async()` and the time residual at $q_{\mathrm{iter}}$ to the RHS:

```cpp
temporal.add_jacobian_async(target, status, derivative, mass);
temporal.add_residual_async(q_iter, target.rhs, status, derivative, mass, history);
```

For pseudo-time stabilization (or combined physical + pseudo-time), call the provider overload `add_jacobian_async(target, status, coefficient)` where `coefficient(cell)` returns a positive local diagonal coefficient such as `V_i / dtau_i`.

## 7. Multi-component (BSR) systems

Use [assembly views](transport-assembly.md) to select consecutive rows and columns of a larger coupled system.

- **Single scalar component in a BSR matrix:** use `transport::assembly::make_system_view(matrix, rhs, assembly, exec, component)` with `Components = 1`. Only `(block, component, component)` and RHS entry `cell * block_size + component` are updated.
- **Full BSR block (`Components × Components`):** pass `transport::assembly::make_block_view(matrix, assembly, exec)` and the RHS pack separately to `add_system_async(matrix_view, rhs, status, derivative, mass, history)`. The same diagonal coefficient $w_0 m_i$ is added to every diagonal entry `(block, c, c)`.
- **Custom target:** supply a struct with `values` (rank-1) or `blocks` (rank-3, `Components × Components`) and `entries.diagonal` (exact extent `owned`, unique in-bounds indices).

The full-block overload adds only to the block diagonal. A scalar slice can also target `(equation, variable)` in each diagonal block through [the two-index assembly overload](scalar/transport-scalar-diffusion.md). The RHS follows the equation index. All updates are additive.

## 8. Completion and diagnostics

| Operation | Execution / completion |
| --- | --- |
| `coefficients()` | Synchronous host computation; no allocations or MPI. |
| `TransientOperator(...)` | Host setup requiring active Kokkos; no kernels. |
| `TimeLevel`, `time_history()`, mass providers | Lightweight value construction; no copies. |
| `status.begin_async()` | Queues flag reset; does not clear equation outputs. |
| `add_system_async()`, `add_jacobian_async()`, `add_residual_async()` | Queue owned-cell kernels on `exec`; no fence, MPI, commit, or history rotation. |
| `AcceptedHistory::accept_step_async()` | Queues owned snapshot copies and updates the latest slot index on the host. |
| `status.check()` | Copies flags, fences `exec`, and aborts via `mpi::require` on error. |

Wrap contributions in one `begin_async()` → `add_*_async()` → `check()` batch on the same execution instance. Use `transient::AssemblyStatus<Exec>` standalone, or register `transient::DiagnosticGroup` alongside spatial groups in one shared `diagnostics::Status`. Kernel flags catch nonfinite/nonpositive masses, nonfinite time-layer values, out-of-bounds diagonals, and overflowing/nonfinite contributions. Failed batches are not rolled back, and `Status` destruction waits for unchecked work without replacing `check()`.
