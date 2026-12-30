# Linear Algebra

`krona::linalg` solves distributed square linear systems `A * x = b` with reusable CSR/BSR sparsity and Kokkos views for assembly. Select the backend at configure time with `KRONA_LINALG_BACKEND`: `TRILINOS` (default, Trilinos 17.2.1) or `AMGX` (CUDA, experimental).

Shared headers under `<krona/linalg/*.hpp>` dispatch to the active backend automatically. Backend-only headers live under `<krona/linalg/trilinos/` and `<krona/linalg/amgx/`. Mesh numbering and host CSR helpers are also available without Trilinos through `krona::linalg_graph`.

## Contents

- [1. Components and backend differences](#1-components-and-backend-differences)
- [2. Quick start](#2-quick-start)
- [3. Distribution and sparsity rules](#3-distribution-and-sparsity-rules)
- [4. Assembly and access batches](#4-assembly-and-access-batches)
- [5. Fixed-size block systems (BSR)](#5-fixed-size-block-systems-bsr)
- [6. Mesh numbering and face assembly](#6-mesh-numbering-and-face-assembly)
- [7. Copying fields to and from vectors](#7-copying-fields-to-and-from-vectors)
- [8. Supported solvers and preconditioners](#8-supported-solvers-and-preconditioners)
- [9. Stopping rules and residual verification](#9-stopping-rules-and-residual-verification)
- [10. Ownership, completion, and lifetime](#10-ownership-completion-and-lifetime)

## 1. Components and backend differences

| Type / Header | Purpose |
| --- | --- |
| `Runtime` (`runtime.hpp`) | Owns backend initialization (and Kokkos if not yet initialized). Construct after MPI, destroy after all algebra objects. |
| `Distribution<Exec>` (`distribution.hpp`) | Maps globally unique row/unknown GIDs to owning ranks in local row order. |
| `CsrInput` (`csr_input.hpp`) | Host CSR offsets and global column IDs (no coefficients). |
| `CsrPattern<Exec>` / `BsrPattern<Exec>` | Reusable sparsity graph, optional input-to-native mapping, and (for BSR) expanded scalar-DOF distribution. |
| `CsrMatrix<Scalar, Exec>` / `BsrMatrix<Scalar, Exec>` | Coefficient storage on a shared pattern. |
| `Vector<Scalar, Exec>` (`vector.hpp`) | Storage for locally owned unknowns only (rank-2 view of shape `(local_size(), 1)`). |
| `Solver<Matrix, PrecScalar>` (`solver.hpp`) | Configures and runs the Krylov solve (`PrecScalar` template parameter is Trilinos-only). |
| `Preconditioner<Matrix, PrecScalar>` (`trilinos/preconditioner.hpp`) | Trilinos-only wrapper managing Ifpack2, MueLu, or a custom factory. |
| `FaceAssemblyPlan<Exec>` (`face_assembly.hpp`) | Builds cell numbering, face-neighbour CSR graph, and device face-to-slot maps. |
| `field_transfer.hpp` | Copies/converts values between KRONA fields/packs and owned vector DOFs. |

Index types (`<krona/linalg/indices.hpp>`) are always `LocalOrdinal = int` and `GlobalOrdinal = long long`, independent of mesh index widths. Scalar types are `float` or `double`.

| Aspect | Trilinos (`TRILINOS`) | AmgX (`AMGX`) |
| --- | --- | --- |
| Precision | Matrix/solver use `Scalar`; preconditioner can use a separate `PrecScalar` (copies & converts coefficients when they differ). | Single precision throughout: `float` selects `AMGX_mode_dFFI`, `double` selects `AMGX_mode_dDDI`. |
| Native storage | Tpetra owns coefficients/vectors (memory space follows Tpetra node ETI). | Kokkos holds assembly buffers in `Exec::memory_space`; AmgX holds its own uploaded copy. |
| Native order | `fillComplete()` may reorder columns; use `pattern.input_to_entry()` or `FaceAssemblyPlan`. | Preserves original input order (`input_to_entry()` is the identity map). |
| Empty ranks | Participate normally in Tpetra collectives. | Participate in KRONA collectives; AmgX creates resources only on ranks owning rows. |
| Extra native options | `trilinos::SolverParameters`, `PreconditionerOptions`, custom `Factory`. | Configured strictly via `SolverOptions` (no `Preconditioner` class). |

Algebraic vectors store **owned unknowns only**—no KRONA halo exchanger or ghost tail is needed. The backend imports remote vector values internally during `apply()` and `solve()`.

## 2. Quick start

This standalone example builds a 4-row-per-rank tridiagonal system (`4` on diagonal, `-1` on off-diagonals) with exact solution `x = 1`, fills the RHS in a Kokkos kernel, solves, and reads the result on the host:

```cpp
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mpi/runtime.hpp>
#include <Kokkos_Core.hpp>
#include <cstdio>
#include <vector>

namespace la = krona::linalg;
using Exec = krona::execution::ExecutionSpace;
using Scalar = krona::SolverReal;
using GO = la::GlobalOrdinal;

int run(krona::mpi::CommView comm) {
    return krona::mpi::guarded([&] {
        Exec exec{};
        constexpr std::size_t rows = 4;
        const GO first = static_cast<GO>(comm.rank()) * static_cast<GO>(rows);
        const GO total = static_cast<GO>(comm.size()) * static_cast<GO>(rows);
        std::vector<GO> gids(rows);
        for (std::size_t i = 0; i < rows; ++i)
            gids[i] = first + static_cast<GO>(i);
        la::Distribution<Exec> distribution{gids, comm};

        la::CsrInput input;
        std::vector<Scalar> coefficients;
        input.row_offsets.push_back(0);
        for (const GO gid : gids) {
            // Diagonal-first order: Trilinos may reorder entries internally.
            input.column_gids.push_back(gid);
            coefficients.push_back(Scalar{4});
            if (gid > 0) {
                input.column_gids.push_back(gid - 1);
                coefficients.push_back(Scalar{-1});
            }
            if (gid + 1 < total) {
                input.column_gids.push_back(gid + 1);
                coefficients.push_back(Scalar{-1});
            }
            input.row_offsets.push_back(input.column_gids.size());
        }

        la::CsrPattern<Exec> pattern{distribution, input, exec};
        la::CsrMatrix<Scalar, Exec> A{pattern};
        A.set_values(coefficients);
        la::Vector<Scalar, Exec> b{A.distribution()}, x{A.distribution()};

        {
            const auto rhs = b.overwrite(exec);
            using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
            Kokkos::parallel_for("fill_rhs", Policy(exec, 0, rows),
                KOKKOS_LAMBDA(std::size_t row) {
                    const GO gid = first + static_cast<GO>(row);
                    rhs(row, 0) = Scalar{4}
                        - (gid > 0 ? Scalar{1} : Scalar{0})
                        - (gid + 1 < total ? Scalar{1} : Scalar{0});
                });
        }
        b.commit();
        x.fill(Scalar{0}, exec);

        la::SolverOptions options;
        options.method = "GMRES";
        options.preconditioner = "RELAXATION"; // Jacobi (Trilinos) / Block Jacobi (AmgX).
        options.maximum_iterations = 200;
        options.restart_length = 30;
        options.verify_residual = true;

        la::Solver solver{A, options};
        const auto result = solver.solve(b, x);
        krona::mpi::require(result.converged, "Linear solve did not converge");

        {
            const auto values = x.read(exec);
            auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, values);
            Kokkos::deep_copy(exec, host, values);
            x.commit(); // Required even for read-only batches.
            if (comm.rank() == 0)
                std::printf("iterations=%d residual=%e x[0]=%g\n",
                    result.iterations, result.residual_norm,
                    static_cast<double>(host(0, 0)));
        }
        return 0;
    });
}

int main(int argc, char** argv) {
    krona::mpi::Runtime mpi{argc, argv, krona::mpi::ThreadLevel::funneled};
    return krona::mpi::guarded([&] {
        Kokkos::ScopeGuard kokkos{argc, argv};
        const auto comm = krona::mpi::CommView::world();
        la::Runtime linear_algebra{comm};
        return run(comm);
    });
}
```

## 3. Distribution and sparsity rules

Construct `Distribution(owned_gids, comm)` collectively on all ranks (including ranks with zero rows):

- GIDs must be nonnegative, `< GlobalOrdinal::max()`, and globally unique. Gaps and arbitrary local order are allowed.
- `CsrInput` lists rows in that exact local order:
  - `row_offsets` has `local_rows + 1` nondecreasing entries starting at `0` and ending at `column_gids.size()` (empty rank: `{0}`).
  - Every column GID must belong to some rank in the distribution. Duplicate columns within a row are rejected.
  - **AmgX distributed rule:** when more than one rank owns rows, every owned column must be referenced somewhere in that owner's local CSR rows (having a diagonal entry in every row satisfies this).
  - **AmgX size limits:** global rows, local nonzeros, and expanded BSR counts must fit in signed 32-bit `int`.

By default (`keep_input_mapping = true`), `CsrPattern` stores `input_to_entry()` (device) and `host_input_to_entry()` (host span), mapping original CSR position `k` to the native coefficient slot. Passing `keep_input_mapping = false` skips those arrays and disables `set_values()` / `set_values_async()`.

Vectors passed to `apply()` and `solve()` must be built from the **exact same native map object** (`A.distribution()` or a copy of it), not a separately constructed map with the same GIDs.

## 4. Assembly and access batches

Choose the assembly path that matches your data layout:

| Data layout | API |
| --- | --- |
| Host array in original CSR order | `A.set_values(std::span<const Scalar>)` (blocking copy). |
| Device view in original CSR order | `A.set_values_async(input, exec)`, then `A.commit()`. |
| Direct native-order kernels | `A.edit_values(exec)` / `A.overwrite_values(exec)` (rank-1 view; translate input slot `k` via `pattern.input_to_entry()(k)`). |
| Mesh-face assembly | `FaceAssemblyPlan::entry_map()` (native slots directly; no input permutation). |

Every `edit*()`, `overwrite*()`, and `read*()` call—on both matrices and vectors—opens or joins an **access batch** on `exec`:

1. Acquire the view on `exec`.
2. Queue kernels/copies on that same `exec`.
3. Drop the view when the batch ends.
4. Call `commit()` before calling `apply()`, `solve()`, host `set_values()`, switching `exec` instances, or freeing external transfer buffers.

Rules to keep in mind:

- `commit()` fences only the recorded `exec` instance and clears the pending flag. **An external `Kokkos::fence()` does not clear the flag.**
- Commit **read-only** batches too.
- `edit*()` preserves existing values; CSR/vector `overwrite*()` skips copying old host data to device (on Trilinos 17.2.1, BSR `overwrite*()` and AmgX `overwrite*()` still alias `ReadWrite`). `overwrite*()` does **not** zero the array.
- Every write access and `set_values*()` increments `revision()`. On the next `prepare()` / `solve()`, a single collective check triggers a refresh/re-upload on all ranks if any rank changed.
- For direct Trilinos `A.native()` edits, finish synchronizing yourself and call `A.mark_modified()` so preconditioning sees the update.

## 5. Fixed-size block systems (BSR)

`BsrPattern(block_graph, B)` expands each block GID `g` into point GIDs `g * B + c` (`c = 0..B-1`). Vectors use `BsrPattern::distribution()` (scalar DOFs, grouped by block row/cell first, then component). All ranks must pass the same positive `B`.

- `set_values()` and rank-1 `set_values_async()` expect original block-graph order with **row-major** dense blocks: `(entry * B + equation) * B + variable`.
- Rank-3 `set_values_async()` expects shape `(local_blocks, B, B)`.
- Direct kernels should use `edit_blocks()`, `overwrite_blocks()`, or `read_blocks()`, indexed as `(native_entry, equation, variable)`. Do not assume the flat buffer is row-major on Trilinos.
- Entry-map slots from `FaceAssemblyPlan` index **whole blocks**, not individual scalars.

## 6. Mesh numbering and face assembly

`build_cell_numbering(mesh, comm)` (in `krona::linalg_graph`, no Trilinos required) assigns rank-contiguous algebraic IDs in existing owned-cell order and exchanges them to ghost cells. It ignores original mesh GIDs. `make_face_csr(mesh, numbering)` builds owned rows containing the diagonal and sorted unique face neighbours (boundary faces excluded; duplicate connecting faces merged).

For device assembly, use `FaceAssemblyPlan`:

```cpp
la::FaceAssemblyPlan<Exec> assembly{host_mesh, comm, exec};
la::CsrMatrix<Scalar, Exec> face_A{assembly.pattern()};
const auto entries = assembly.entry_map();
// entries.diagonal(cell): owned cell diagonal slot
// entries.owner_entries(face): owner -> neighbour (face < n_inner_faces)
// entries.neighbour_entries(face): neighbour -> owner (face < n_internal_faces)
```

Boundary faces have no off-diagonal entry; add their terms to the diagonal and RHS. Because `FaceAssemblyPlan` disables `input_to_entry()`, assemble through `entry_map()` rather than `set_values*()`. Use atomic accumulation (or row-owned kernels) when multiple faces can touch the same cell pair. Clear coefficients before additive assembly, and rebuild the plan if topology, halo, or local numbering changes.

## 7. Copying fields to and from vectors

Include `<krona/linalg/field_transfer.hpp>`. Transfers copy/convert values between separate allocations, respect component strides, and leave field ghost/boundary tails untouched.

| Async API (call `vector.commit()` afterward) | Blocking API | Layout |
| --- | --- | --- |
| `vector.copy_from_component_async(view, exec)` / `copy_to_component_async(view, exec)` | Without `_async` | Single rank-1 component in owned row order. |
| `copy_from_field_async(vector, field, exec)` / `copy_to_field_async(...)` | Without `_async` | One field: DOF `cell * N + component`. |
| `copy_from_fields_async(vector, fields::pack(...), exec)` / `copy_to_fields_async(...)` | Without `_async` | Multiple fields/components concatenated inside each owned cell. |
| `copy_from_fields_async(vector, exec, f1, f2, ...)` / `copy_to_fields_async(...)` | Without `_async` | Variadic shorthand for `fields::pack(f1, f2, ...)`. |

Mixed scalar types and `const` inputs are supported. Unpacking writes through each field's exact scalar type. Source/destination buffers must not alias vector storage, and unpack destinations must not overlap each other.

## 8. Supported solvers and preconditioners

Pass `SolverOptions` to `Solver{A, options}`. Names are **case-insensitive** (normalized to uppercase). All ranks must pass the same options.

### Common `SolverOptions` fields

| Field | Default | Meaning |
| --- | --- | --- |
| `method` | `"FGMRES"` | Solver name (see backend tables below). |
| `preconditioner` | `"RELAXATION"` | Preconditioner name (see backend tables below). `""` or `"NONE"` disables it. |
| `relative_tolerance` | Unset → `1e-5` (`float`), `1e-10` (`double`) | Relative target in `[0, 1)`. |
| `absolute_tolerance` | `0` | Absolute target (`>= 0`). At least one tolerance must be `> 0`. |
| `verify_residual` | `false` | Recompute true `b - A*x` after iteration and base `converged` on its norm. |
| `maximum_iterations` | `500` | Max iterations (`0` checks initial residual only, without starting the solver). |
| `restart_length` | `50` | Krylov restart length (`Num Blocks` in Belos; `gmres_n_restart` in AmgX). Must be `> 0` on AmgX even for non-GMRES methods. |
| `side` | `PreconditioningSide::Automatic` | `Automatic`, `Left`, or `Right` (see constraints below). |

### Trilinos backend (`Belos` + `Ifpack2` / `MueLu`)

#### Trilinos solvers (`options.method`)

| `options.method` | Backend manager | `side = Automatic` | Allowed `side` | Notes |
| --- | --- | --- | --- | --- |
| `"GMRES"` | Belos `GMRES` | `Right` | `Left` or `Right` | `restart_length` sets `Num Blocks` unless overridden in `SolverParameters::solver`. |
| `"FGMRES"` (default) | Belos `FLEXIBLE GMRES` (alias) | `Right` | **`Right` only** (when preconditioned) | `FGMRES` is rewritten to `FLEXIBLE GMRES` automatically. |
| `"FLEXIBLE GMRES"` | Belos `FLEXIBLE GMRES` | `Right` | **`Right` only** (when preconditioned) | Same as `"FGMRES"`. |
| `"BICGSTAB"` | Belos `BICGSTAB` | `Right` | **`Right` only** (when preconditioned) | Rejects `Left` when preconditioning is enabled. |
| Any name ending in `"CG"` (e.g. `"CG"`, `"PSEUDOBLOCK CG"`) | Belos manager | `Left` | `Left` or `Right` | Marks linear problem Hermitian/symmetric (`setHermitian(true)`). |
| `"MINRES"` | Belos `MINRES` | `Left` | `Left` or `Right` | Marks linear problem Hermitian/symmetric. |
| Any other Belos factory name | `Belos::SolverFactory::create()` | `Right` | `Left` or `Right` | Must expose `"Convergence Tolerance"` and `"Maximum Iterations"`. |

KRONA enforces common stopping controls during `solve()` (disabling Belos residual scaling when supported). If `Maximum Restarts` is not explicitly set in `SolverParameters::solver`, KRONA computes enough restarts to reach `maximum_iterations`. Note: choosing `CG`/`MINRES` tells Belos the matrix is symmetric—it does not check symmetry or definiteness.

#### Trilinos preconditioners (`options.preconditioner`)

| `options.preconditioner` | Backend | Defaults applied by KRONA | Notes / restrictions |
| --- | --- | --- | --- |
| `""` or `"NONE"` | Disabled | — | No preconditioner is built or applied. |
| `"AMG"` or `"MUELU"` | MueLu | **CSR:** `sa`, `V`-cycle, `CHEBYSHEV` smoother, `use kokkos refactor = true`. **BSR:** `unsmoothed`, `V`-cycle, `RELAXATION` (`Jacobi`) smoother & coarse solver (8 sweeps), `number of equations = block_size`, `use kokkos refactor = false`. | Default `reuse: type = "none"` (rebuilds hierarchy on coefficient changes). Set `reuse: type` to a supported MueLu policy to reuse it. BSR requires `use kokkos refactor = false` and `number of equations == block_size`. |
| `"RELAXATION"` | Ifpack2 `RELAXATION` | `relaxation: type = "Jacobi"` | Override via `options.trilinos` or `parameters` (e.g. `Gauss-Seidel`, `Symmetric Gauss-Seidel`, sweeps, damping). Multi-threaded/two-stage GS variants require CSR, not BSR. |
| `"SCHWARZ"` | Ifpack2 `SCHWARZ` | **BSR:** `inner preconditioner name = "RBILUK"`, `schwarz: overlap level = 0`. | Required wrapper for local subdomain solvers. **BSR on Trilinos 17.2.1 requires zero overlap.** |
| Any other Ifpack2 name (e.g. `"RILUK"`, `"ILUT"`, `"CHEBYSHEV"`) | `Ifpack2::Factory::create<RowMatrix>()` | Passed straight through | Symbolic `initialize()` runs once per graph; `compute()` reruns on coefficient updates (or every `preconditioner_update_every` revisions). |

#### Optional Trilinos tuning (`options.trilinos`)

`SolverOptions::trilinos` exposes common Belos and Ifpack2 knobs without requiring `Teuchos::ParameterList` in calling code. Other backends (including AmgX) ignore these fields. Unset optional values keep backend defaults, and explicit entries in `trilinos::SolverParameters` take precedence.

| Field (`options.trilinos`) | Default | Applies to | Notes |
| --- | --- | --- | --- |
| `orthogonalization` | Unset | Belos solvers exposing `"Orthogonalization"` | e.g. `"ICGS"`, `"IMGS"`, `"DGKS"`. Ignored by solvers without that parameter. |
| `relaxation_type` | Unset (`"Jacobi"`) | Ifpack2 `RELAXATION` | e.g. `"Jacobi"`, `"Gauss-Seidel"`, `"Symmetric Gauss-Seidel"`. |
| `relaxation_sweeps` | Unset (`1`) | Ifpack2 `RELAXATION` | Positive integer sweep count. |
| `relaxation_damping` | Unset (`1.0`) | Ifpack2 `RELAXATION` | Finite positive damping factor. |
| `rbiluk_level_of_fill` | Unset (`0`) | `RBILUK` (directly or inside `SCHWARZ`) | Nonnegative fill level (`fact: iluk level-of-fill`). |
| `preconditioner_update_every` | `1` | All Trilinos preconditioners | Matrix revisions between numerical refreshes after initial setup (`>= 1`). |

In `compressible_solver` and `scalar_transport`, these map directly to the optional `[flow.linear_solver.trilinos]` and `[scalars.<field>.linear_solver.trilinos]` tables in TOML (also ignored under AmgX). For example:

- **CPU-focused BSR preset:** `method = "FGMRES"`, `preconditioner = "SCHWARZ"`, `rbiluk_level_of_fill = 0` (or `1`), `preconditioner_update_every = 10` (avoids refactoring `RBILUK` every pseudo-time step).
- **Parallel/GPU-friendly relaxation preset:** `method = "FGMRES"`, `preconditioner = "RELAXATION"`, `relaxation_type = "Jacobi"`, `relaxation_sweeps = 2` (or `3`), `relaxation_damping = 0.9`.
- **Standard `GMRES`:** setting `orthogonalization = "IMGS"` avoids extra `ICGS` orthogonalization cost.

Pass native parameters via `trilinos::SolverParameters` (third argument to `Solver`), or supply a custom `Preconditioner::Factory` callback (fourth argument):

```cpp
#include <krona/linalg/trilinos/solver_parameters.hpp>

la::SolverOptions opts;
opts.method = "GMRES";
opts.preconditioner = "RELAXATION";

la::trilinos::SolverParameters native;
native.solver.set("Num Blocks", 40);
native.preconditioner.set("relaxation: type", "Symmetric Gauss-Seidel");
native.preconditioner.set("relaxation: sweeps", 2);

la::Solver<decltype(A), krona::PreconditionerReal> solver{A, opts, native};
```

For a custom factory, pass `(const RCP<const native_matrix_in_PrecScalar>& A_prec, const RCP<inner_operator>& prev) -> RCP<inner_operator>`. It must return a non-null operator whose domain and range maps match the matrix distribution (wrap local subdomain solvers in `SCHWARZ`).

### AmgX backend (`AMGX`)

AmgX has no separate `Preconditioner` class and no native parameter-list override. Everything is controlled through `SolverOptions`.

#### AmgX solvers (`options.method`)

| `options.method` | AmgX solver | `side = Automatic` | Allowed `side` | Notes |
| --- | --- | --- | --- | --- |
| `"GMRES"` | `GMRES` | `Right` | **`Right` only** | Uses `gmres_n_restart = restart_length`. |
| `"FGMRES"` (default) / `"FLEXIBLE GMRES"` | `FGMRES` | `Right` | **`Right` only** | Uses `gmres_n_restart = restart_length`. |
| `"CG"` / `"PCG"` | `PCG` | `Left` | **`Left` only** | Symmetric solver. |
| `"BICGSTAB"` / `"PBICGSTAB"` | `PBICGSTAB` | `Right` | **`Right` only** | — |
| `"AMG"` | Standalone aggregation `AMG` | — | Must have `preconditioner` empty, `"NONE"`, or `"NOSOLVER"` | `V`-cycle, `selector=SIZE_2`, 1 pre/post `BLOCK_JACOBI` sweep (`relaxation_factor=0.8`), `coarse_solver=NOSOLVER`. `maximum_iterations` caps V-cycles. |

Any other method string aborts with `AmgX: unsupported linear solver`.

#### AmgX preconditioners (`options.preconditioner`)

All enabled AmgX preconditioners run with `max_iters = 1` and `monitor_residual = 0`:

| `options.preconditioner` | AmgX preconditioner | Fixed internal settings |
| --- | --- | --- |
| `""`, `"NONE"`, or `"NOSOLVER"` | `NOSOLVER` (disabled) | No preconditioning. |
| `"RELAXATION"` or `"BLOCK_JACOBI"` | `BLOCK_JACOBI` | `relaxation_factor = 1`. |
| `"AMG"` | `AMG` | 1 aggregation `V`-cycle, `selector=SIZE_2`, 1 pre/post `BLOCK_JACOBI` sweep (`relaxation_factor=0.8`), `coarse_solver=NOSOLVER`. |
| `"MULTICOLOR_GS"` | `MULTICOLOR_GS` | 1 sweep. |
| `"MULTICOLOR_SGS"` | `MULTICOLOR_GS` | `symmetric_GS = 1` (1 sweep). |
| `"MULTICOLOR_DILU"` | `MULTICOLOR_DILU` | 1 sweep. |

Any other preconditioner string aborts with `AmgX: unsupported preconditioner`.

## 9. Stopping rules and residual verification

Both backends compute the same absolute stopping threshold from the initial state:

$$\tau = \max(\mathrm{absolute\_tolerance},\; \mathrm{relative\_tolerance} \cdot R),$$

where `R = ||b||_2` if `b` is nonzero, and `R = ||b - A * x_0||_2` if `b` is zero.

- `solve(b, x)` uses the current values in `x` as the initial guess.
- `solve_from_zero(b, x, rhs_norm, exec)` clears `x` on `exec` (even on early exit), trusts the caller-supplied global `rhs_norm`, and skips the initial `A * x` and norm reduction.
- **When `verify_residual = false` (default):** `converged` equals the backend status (`krylov_converged`). No extra final `A * x` or norm reduction runs. `residual_checked` is `false`, and `residual_norm` / `relative_residual` are `NaN`.
- **When `verify_residual = true`:** KRONA recomputes `r = b - A * x` after iteration, sets `residual_checked = true`, fills `residual_norm` and `relative_residual`, and sets `converged = (||r||_2 <= tau)`. `krylov_converged` still reports the backend's own flag, so the two flags can differ.
- **Early exits** (initial guess already satisfies `<= tau`, `maximum_iterations == 0`, or globally empty system) skip iteration and preconditioning setup and always report `residual_checked = true` with the known residual.

## 10. Ownership, completion, and lifetime

- **Shared handles vs borrowed matrices:** copying `Distribution`, `CsrPattern`, `BsrPattern`, or `FaceAssemblyPlan` shares the underlying allocations (not a deep copy). Matrices and vectors are non-copyable. `Solver` and `Preconditioner` **borrow** `const Matrix&`—keep the matrix object alive longer than the solver/preconditioner.
- **Non-reentrant:** `Solver`, `Preconditioner`, and mixed-precision adapters cache mutable scratch buffers; do not call them concurrently.
- **Runtime order:** construct `mpi::Runtime` → `Kokkos::ScopeGuard` → `linalg::Runtime` → algebra objects, and destroy them in exact reverse order. On AmgX, process-wide memory pools stay live until `linalg::Runtime` shuts down.

| Operation | Collective? | Blocking / completion |
| --- | --- | --- |
| `Distribution`, `expanded()`, `CsrPattern`, `BsrPattern`, `FaceAssemblyPlan` | Yes | Blocking; uploads complete before return. |
| `CsrMatrix` / `BsrMatrix` construction | Yes (Trilinos) / Local (AmgX) | Trilinos fences before return; AmgX defers upload until first `apply()` / `prepare()` / `solve()`. |
| `Vector` construction | Local | Allocates and zeroes owned values. |
| Host `set_values()` | Local | Blocking host copy; requires committed matrix. |
| `edit*()`, `overwrite*()`, `read*()`, `*_async()` | Local | Opens/joins access batch on `exec`; no final fence. Call `commit()`. |
| `commit()` | Local | Fences pending `exec` and clears pending flag. Also called by destructors. |
| `fill()`, field/component transfers without `_async` | Local | Submits async op, then calls `commit()`. |
| `apply(x, y, alpha, beta)` | Yes | Blocking; rejects `x == y` and uncommitted operands. |
| `prepare()` / `solve()` / `solve_from_zero()` | Yes | Blocking; refreshes/re-uploads collectively if any rank modified its matrix. |

Backend ownership details match Trilinos 17.2.1 ([Map](https://github.com/trilinos/Trilinos/blob/trilinos-release-17-2-1/packages/tpetra/core/src/Tpetra_Map_def.hpp), [CrsGraph](https://github.com/trilinos/Trilinos/blob/trilinos-release-17-2-1/packages/tpetra/core/src/Tpetra_CrsGraph_decl.hpp), [BlockCrsMatrix](https://github.com/trilinos/Trilinos/blob/trilinos-release-17-2-1/packages/tpetra/core/src/Tpetra_BlockCrsMatrix_def.hpp)) and AmgX 2.5.
