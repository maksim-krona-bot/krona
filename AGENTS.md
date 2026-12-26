# AGENTS.md

Instructions for AI coding agents working in the **KRONA** repository.
Everything written in this repository (code, comments, docs, commit messages, Issues, PRs) must be in English.

## 1. Hard Rules

These are never negotiable. Details are in the sections below.

1. Never push to `main` or to the upstream repository. Work on a branch, push it to the bot fork (`origin`), and open a PR against `upstream/main`.
2. Never change physics, equations, or numerical schemes without an Issue and a linked PR that justifies the change.
3. Never hardcode `double` or `int` in library code. Use the type aliases from `<krona/config.hpp>`.
4. Never leave compiler warnings in `include/`, `src/`, or `apps/`.
5. Never make CI or tests pass by weakening them: no edits to `.github/`, no skipped or deleted tests, no loosened tolerances.
6. Never drop or overwrite the maintainer's changes when resolving a conflict.
7. Update `docs/` in the same PR as any change to behavior, interfaces, or contracts.
8. If a task needs an architectural decision that is not settled, stop and open an Issue instead of guessing.

## 2. Project Overview

**KRONA** (*Kokkos-based Reusable Operators for Numerical Applications*) is a C++20 framework for distributed finite-volume simulations on unstructured meshes.

- **Current focus:** fluid and gas dynamics (compressible flow and scalar transport solvers).
- **Long-term direction:** a modular, general-purpose multi-physics solver. Keep abstractions clean, reusable, and free of fluid-specific assumptions where possible.

### Repository Layout

- `include/krona/`: public headers, template operators, Kokkos device kernels, grouped by domain (`mpi`, `mesh`, `fields`, `halo`, `linalg`, `numerics`, `boundary`, `transport`, `solvers`, ...).
- `src/`: non-header implementations (MPI wrapper, mesh host/partitioning/I/O, config parsers, linalg backends).
- `apps/`: executables (`mesh_generator`, `mesh_partitioner`, `scalar_transport`, `compressible_solver`).
- `tests/`: unit, contract, numerical, and multi-rank MPI CTest suites.
- `examples/`: end-to-end mesh generation (`.toml`) and transport (`compressible/`, `scalar/`) cases.
- `docs/`: one plain-English document per module, plus `BUILD.md` and `SETUP.md`.
- `scripts/`: mesh conversion utilities.

## 3. Architectural Pillars

Every change must preserve these properties.

1. **Performance portability (Kokkos).** On-node computation uses Kokkos (`KRONA_EXECUTION_SPACE`: `SERIAL`, `OPENMP`, `CUDA`, `HIP`). Kernels must run on any host or device space: no host-only loops and no raw host pointers inside device code. Keep host-only logic (I/O, partitioning, config parsing) separate from device operators.
2. **Distributed and asynchronous execution (MPI + Kokkos).** Inter-rank parallelism uses MPI 3.1+. Respect data ownership, halo exchange, collective semantics, and explicit host/device synchronization. Do not add hidden blocking or implicit synchronization.
3. **Configurable precision (`<krona/config.hpp>`).** Precision and index widths are fixed at configure time (`KRONA_PRECISION_PROFILE`, `KRONA_LOCAL_INDEX_BITS`, `KRONA_GLOBAL_INDEX_BITS`). Use the role-specific aliases (see `docs/BUILD.md` for defaults) and convert between roles explicitly and safely:
   - `krona::StorageReal`: stored field arrays.
   - `krona::ComputeReal`: local physics and flux computations.
   - `krona::AccumulationReal`: reductions and residual/flux accumulation.
   - `krona::GeometryReal`: mesh geometry.
   - `krona::SolverReal`: linear system values and iterative solvers.
   - `krona::PreconditionerReal`: preconditioner scalar type.
   - `krona::LocalIndex`, `krona::GlobalIndex`: signed mesh indices.
4. **Modular backends and optional dependencies.** Linear algebra is pluggable (`KRONA_LINALG_BACKEND`: `TRILINOS`, `AMGX`, `NONE`); core numerics must not leak backend types across module boundaries. Mesh I/O and partitioning (`KRONA_ENABLE_CGNS`, `KRONA_ENABLE_PARTITIONING`) are optional and depend on parallel HDF5, 64-bit parallel CGNS, KaMinPar, TBB, and `toml++`. Keep target dependencies narrow and follow the target structure in `CMakeLists.txt`.

## 4. Design Philosophy

KRONA values long-term clarity, extensibility, and performance over quick patches.

- **Modularity.** Keep module boundaries crisp and the dependency graph acyclic and minimal. Add no cross-module shortcuts or new dependencies without a clear architectural need. Prefer compile-time, zero-overhead C++20 abstractions (templates, concepts, value/view types) on Kokkos hot paths.
- **No band-aids.** Do not hide design flaws behind special cases, duplicated logic, or fragile workarounds.
- **Refactoring is welcome, with scope.** If a task exposes a weak abstraction, redesigning that module is encouraged. Keep small tasks focused. For a redesign that spans several modules, motivate the trade-offs or open an Issue first.
- **New modules.** All standards in this file apply, but there are no preset contents for a new module. Agree on its responsibilities and architecture in an Issue before implementing it.
- **Physics and numerics.** Changing governing equations, physical models, or discretizations requires an Issue plus a linked PR that explains what is wrong with the current version and validates the change.

## 5. Code Style, Documentation & Organization

All code gets thorough human review. Readability comes first.

### Documentation Tone

- Write `docs/` and code comments in clear, direct, everyday technical English, without stiff formalism.
- Explain **what** a component does, **why** it exists, **what goes in**, and **what comes out**, in short plain sentences.
- Use inline `//` comments only for non-obvious invariants or for *why* a choice was made.
- Before changing a module, read its file in `docs/`. After any change to behavior, interfaces, contracts, or cross-module links, update every affected `docs/*.md` in the same PR so the docs stay consistent with each other.

### Doxygen Rules

- Document every class, struct, function, template parameter (`@tparam`), parameter (`@param`), and return value (`@return`), with `@brief` and, where useful, `@details`.
- Templates are used heavily, and an undocumented template parameter makes code unreadable. Each `@tparam` states the contract: what the type must provide and how it is used.
- Use `///` blocks above declarations. Document every data member with a trailing `///<` comment, aligned vertically across the block. Group related members with a short `//` comment.
- Small examples reference: `include/krona/boundary/context.hpp`.

### Naming & Consistency

- Equivalent concepts get equivalent file and type names in every module. Example: the bundle of borrowed mesh and geometry views used by kernels is `StencilData` in `stencil_data.hpp`. Do not introduce outliers.

### Warnings & Conversions

- `include/`, `src/`, and `apps/` must compile with zero warnings under `krona_warnings` (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow`). Use explicit `static_cast` and well-typed expressions instead of implicit narrowing or suppressions.
- Warnings are tolerated only inside `tests/`.

### File Granularity

- Keep files small and focused. Split distinct responsibilities (configuration, kernel details, host adapters, validation, status types) into separate headers and sources instead of growing thousand-line files.

## 6. Git Workflow & Review

### Branches and `main`

- Never commit directly to `main`, and never push to the upstream repository. Create a descriptive branch from an up-to-date `upstream/main` (`fix/...`, `unify/...`, `refactor/...`, `perf/...`, `docs/...`, `test/...`, `feat/...`, `ci/...`), push it to `origin` (the bot fork), and open a PR against `upstream/main`.
- Fast-forward `origin/main` from `upstream/main` only.
- `upstream/main` is protected: a PR is required, the CI check `build-and-test` must pass, force pushes and deletions are blocked, and only **squash merge** is enabled. Each merged PR becomes one commit on `main`.
- With squash merge, the **PR title becomes the commit message**. Format it as `<type>(<scope>): <summary>`, for example `fix(halo): handle empty send list`.
- One PR is one topic and one module. Never rewrite several independent modules in one PR, and do not reformat, rename, or reorder code outside the task. If a refactor splits into sequential steps, make each step compile, pass tests, and stay easy to review.

### Staying in Sync & Resolving Conflicts

The maintainer works on `main` in parallel, so branches go stale quickly.

- **Start of a task:** `git fetch upstream`, then `git switch -c <type>/<topic> upstream/main`.
- **Before opening a PR, and whenever it falls behind or conflicts:** `git fetch upstream && git rebase upstream/main` on your own branch. Never merge `upstream/main` into a work branch.
- **After a rebase:** rebuild and rerun the affected tests (a clean text merge can still break the code), then publish with `git push --force-with-lease origin <branch>`. Never use plain `--force`, and never rewrite history on `upstream`.
- **Conflict rule:** what is already in `upstream/main` is the maintainer's and takes precedence. Re-apply the intent of your change on top of it. If the two intents cannot be reconciled, stop and describe the conflict in a PR comment.
- **Active areas:** if the task or an open Issue/PR says the maintainer is working in a module or directory, do not touch files there.

### Workflow by Task Category

| Task | Process |
|---|---|
| **Unification & documentation** (comments, `docs/`, style, names of equivalent files and types; not architecture changes) | PR directly, with a short summary of what was unified or documented. |
| **Bug fix** | PR directly. State how to reproduce the bug, its root cause, and how the fix and test verify it. |
| **Architecture improvement or simplification** (simpler design with equal or better capability is preferred) | **Issue first**, with concrete arguments and the proposed design. Link a ready PR with `Closes #<id>` or `Refs #<id>`. If alignment is needed, open only the Issue. |
| **Performance** | Issue with bottleneck analysis, then a linked PR (`Closes #<id>`) with reproducible before/after measurements (hardware, backend, configuration). |
| **Physics, numerical schemes** | Issue and linked PR with rigorous justification. |
| **New module** | Design agreed in an Issue before any implementation. |
| **Other** (new tests, features, build/tooling) | PR directly, or an Issue first if requirements or cross-module trade-offs are unclear. |

## 7. Building, Testing & Verification

### Resource Limits

- Build with at most `--parallel 3`, unless explicitly authorized otherwise.
- Tests and examples may use up to 4 MPI ranks (1, 2, 3, or 4). Run `ctest` sequentially, without `--parallel`, so multi-rank tests do not oversubscribe the machine.

### Required Builds

By default, always build `SERIAL` with `nvcc_wrapper` (against `<deps-install>/trilinos-17.2.1`). Build `CUDA` (`build/cuda-fp64`) **only when explicitly requested**.

`FP64` is the baseline profile. Check `MIXED` or `FP32` only when the change affects mixed-precision types or conversions.

- **With a GPU available:** build and run CTest on `SERIAL` with `nvcc_wrapper` (`build/serial-fp64`). Do the same for `CUDA` (`build/cuda-fp64`) only when explicitly requested.
- **Without a GPU (GPU-less sandbox):** Kokkos built with CUDA aborts in `Kokkos::initialize()` without a GPU, even for `SERIAL`. In this environment:
  - Still **compile** `SERIAL` (all targets, including tests) with `OMPI_CXX=<deps-install>/trilinos-17.2.1/bin/nvcc_wrapper` against `<deps-install>/trilinos-17.2.1`.
  - Also build and run CTest on a separate CPU-only `SERIAL` build against `<deps-install>/trilinos-17.2.1-cpu`, without `nvcc_wrapper`.
  - If `CUDA` is explicitly requested, only **compile** it (all targets, including tests) with `nvcc_wrapper` against `<deps-install>/trilinos-17.2.1`, and state clearly that CUDA runtime tests were not executed.

```bash
# SERIAL (CPU-only Trilinos prefix, no nvcc_wrapper — runnable in a GPU-less sandbox)
cmake -S . -B build/serial-fp64 -G Ninja \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="<deps-install>/trilinos-17.2.1-cpu;<deps-install>/cgns-4.5.2-i64;<deps-install>/kaminpar-3.7.3" \
    -DKRONA_EXECUTION_SPACE=SERIAL -DKRONA_LINALG_BACKEND=TRILINOS \
    -DKRONA_PRECISION_PROFILE=FP64 \
    -DKRONA_LOCAL_INDEX_BITS=32 -DKRONA_GLOBAL_INDEX_BITS=64 \
    -DBUILD_TESTING=ON
cmake --build build/serial-fp64 --parallel 3

# nvcc_wrapper builds (SERIAL always; CUDA only when explicitly requested):
#   prefix <deps-install>/trilinos-17.2.1 instead of the -cpu one
#   OMPI_CXX="<deps-install>/trilinos-17.2.1/bin/nvcc_wrapper" before cmake (configure AND build)
#   add -DCMAKE_CXX_SCAN_FOR_MODULES=OFF (CMake >= 3.28 with GCC >= 14 under nvcc_wrapper)
#   for CUDA: build/cuda-fp64 and -DKRONA_EXECUTION_SPACE=CUDA
```

### Tests and Examples

- Run the full suite with `ctest --test-dir <build-dir> --output-on-failure`: always on `SERIAL` (CPU-only build when there is no GPU), and on `CUDA` when explicitly requested and a GPU is available.
- Zero failing tests. `Skipped` is acceptable only when CTest preconditions skip a test (disabled optional backend, missing hardware).
- Before and after changing a solver, transport, numerics, or performance-critical module, run the relevant cases from `examples/mesh/generation/` and `examples/transport/` (`compressible/` or `scalar/`) to check residual convergence, output correctness, and runtime (on GPU if available, otherwise on `SERIAL`, up to 4 ranks).
- Check zero warnings in non-test targets, for example with `-DKRONA_WARNINGS_AS_ERRORS=ON` and `BUILD_TESTING=OFF`, or by inspecting the build output.

### Continuous Integration

- `.github/workflows/ci.yml` runs on every PR and on every push to `main`. The job `build-and-test` configures a **lightweight** build (Ubuntu, `SERIAL`, `KRONA_LINALG_BACKEND=NONE`, CGNS and partitioning off, `BUILD_TESTING=ON`), builds it, and runs `ctest`. A PR cannot be merged until it is green.
- **CI does not replace local verification.** It does not cover Trilinos, AmgX, CGNS, partitioning, CUDA, or `examples/`. Everything above and the PR report below remain mandatory.
- After pushing, check the CI result. If your change broke it, fix it with a new commit on the same branch. Do not ask for a merge while CI is red.
- Never make CI green by weakening it (see Hard Rules). CI and tooling changes are separate Build/Tooling PRs, opened only when the maintainer asks.
- If a failure looks unrelated to your change (flaky test, runner or environment problem), do not work around it. Report it in the PR with a link to the failing run.
- PRs from the bot fork may need the maintainer to approve the workflow run. Say in the PR description if CI is waiting for approval.

### Workspace Hygiene

- Keep `build/`, logs, temporary benchmarks, and helper scripts out of git (use gitignored paths or an external scratch directory). Never commit stray artifacts or environment-specific hacks.

## 8. Pull Request Report

Every PR description must state what was actually verified:

- Which configurations were configured and compiled (`SERIAL`, `CUDA`, `TRILINOS`/`AMGX`, precision profile).
- Exact `ctest` results (passed and skipped counts), and which suites were compile-only because no GPU was available.
- Which `examples/` cases were run, with residual and timing comparisons for solver or performance work.
- The CI result (`build-and-test`): passed, failed, or waiting for approval, with a link to the run.
