# AGENTS.md

Instructions for AI coding agents working in the **KRONA** repository.
All code, documentation, comments, commit messages, issues, and pull requests in this repository must be written in English.

## 1. Project Overview & Scope

**KRONA** (*Kokkos-based Reusable Operators for Numerical Applications*) is a high-performance C++20 scientific computing framework for distributed finite-volume simulations on unstructured meshes.

- **Current focus:** Fluid and gas dynamics (CFD — compressible and scalar transport solvers).
- **Long-term direction:** A modular, general-purpose multi-physics solver. Keep abstractions clean, reusable, and decoupled from fluid-specific assumptions where appropriate.

### Repository Layout

- `include/krona/` — public headers, template operators, and Kokkos device kernels (grouped by domain: `mpi`, `mesh`, `fields`, `halo`, `linalg`, `numerics`, `boundary`, `transport`, `solvers`, etc.).
- `src/` — non-header implementations (MPI wrapper, mesh host/partitioning/I/O, config parsers, linalg backends).
- `apps/` — executable drivers (`mesh_generator`, `mesh_partitioner`, `scalar_transport`, `flow_steady`).
- `tests/` — unit, contract, numerical, and multi-rank MPI CTest suites.
- `examples/` — end-to-end mesh generation (`.toml`) and transport (`flow/`, `scalar/`) cases.
- `docs/` — plain-English module documentation, build instructions (`BUILD.md`), and setup guide (`SETUP.md`).
- `scripts/` — mesh conversion utilities and helper documentation.

## 2. Core Architectural Pillars

Every design decision and code change must preserve these foundational properties:

1. **Device Performance Portability (Kokkos)**
   - On-node computation is built on **Kokkos** (`KRONA_EXECUTION_SPACE`: `SERIAL`, `OPENMP`, `CUDA`, `HIP`).
   - Computational kernels must be portable across host and device execution/memory spaces. Never write host-only loops or raw host pointers inside device-executable kernels, and keep host-only logic (I/O, mesh partitioning, config parsing) cleanly separated from device operators.

2. **Distributed, Parallel, and Potentially Asynchronous Execution (MPI + Kokkos)**
   - Inter-rank parallelism uses **MPI** (`MPI 3.1+`), combined with Kokkos execution within each rank.
   - Respect distributed data ownership, halo exchanges, collective semantics, and explicit host/device synchronization. Do not introduce hidden blocking or implicit synchronization that undermines asynchronous or multi-rank execution.

3. **Configurable Mixed Precision (`<krona/config.hpp>`)**
   - Precision and index widths are configured at CMake configure time (`KRONA_PRECISION_PROFILE`: `FP32`, `FP64`, `MIXED`; `KRONA_LOCAL_INDEX_BITS` and `KRONA_GLOBAL_INDEX_BITS`: `32` or `64`).
   - Always use the generated role-specific type aliases from `<krona/config.hpp>` (see `docs/BUILD.md`) instead of hardcoding `double` or `int`:
     - `krona::StorageReal` — stored field arrays (`KRONA_MIXED_STORAGE_PRECISION`, `MIXED` default: `FP32`)
     - `krona::ComputeReal` — local physics/flux computations (`KRONA_MIXED_COMPUTE_PRECISION`, `MIXED` default: `FP64`)
     - `krona::AccumulationReal` — reductions and flux/residual accumulation (`KRONA_MIXED_ACCUMULATION_PRECISION`, `MIXED` default: `FP64`)
     - `krona::GeometryReal` — mesh geometry quantities (`KRONA_MIXED_GEOMETRY_PRECISION`, `MIXED` default: `FP64`)
     - `krona::SolverReal` — linear system matrix/vector values and iterative solvers (`KRONA_MIXED_SOLVER_PRECISION`, `MIXED` default: `FP64`)
     - `krona::PreconditionerReal` — Trilinos preconditioner scalar type (`KRONA_MIXED_PRECONDITIONER_PRECISION`, `MIXED` default: `FP32`; matches `SolverReal` under `AMGX`)
     - `krona::LocalIndex`, `krona::GlobalIndex` — signed mesh index types (`std::int32_t` / `std::int64_t`)
   - Be explicit and safe when converting between precision roles or index widths.

4. **Modular Backends & Optional Dependencies**
   - Linear algebra is pluggable via `KRONA_LINALG_BACKEND` (`TRILINOS`, `AMGX`, `NONE`). Core numerics and operators must not leak backend-specific types across module boundaries.
   - Mesh I/O and partitioning (`KRONA_ENABLE_CGNS`, `KRONA_ENABLE_PARTITIONING`) are optional at build time and rely on Parallel HDF5, 64-bit Parallel CGNS, KaMinPar (`dKaMinPar`), TBB, and `toml++`. Keep target dependencies narrow and respect the modular CMake target structure in `CMakeLists.txt`.

## 3. Architecture, Extensibility & Code Quality Philosophy

KRONA prioritizes long-term **clarity, extensibility, performance, and zero technical debt** over quick patches.

- **Strict Modularity & Minimal Dependencies:**
  - Keep module boundaries crisp and dependency graphs acyclic and minimal (aligned with the target hierarchy in `CMakeLists.txt`).
  - Never introduce convenient cross-module shortcuts or extra third-party/internal dependencies without a clear architectural need.
  - Design abstractions to support future physics modules and backends cleanly, favoring compile-time / zero-overhead C++20 abstractions (templates, concepts, value/view types) over runtime overhead on Kokkos hot paths.
- **No Band-Aids or Technical Debt:**
  - Do not paper over design flaws with special-case hacks, duplicated logic, or fragile workarounds.
  - Clean, maintainable architecture and high performance take precedence over minimizing edits.
- **Welcomed Refactoring (With Clear Scope):**
  - If implementing a feature or fixing a bug exposes a flaw in an existing module's abstraction, redesigning or rewriting that module is encouraged rather than building on a weak foundation.
  - Keep small, localized tasks focused, and when a real architectural redesign across multiple modules is warranted, clearly motivate the design trade-offs (or raise an Issue / proposal first for large cross-cutting changes) so the resulting architecture remains cohesive.
- **New Modules (Discuss Design & Scope First):**
  - All general standards in this document (coding style, `///` / `///<` documentation, file granularity, zero warnings, Kokkos/MPI/precision pillars, and narrow dependencies) apply equally to new modules.
  - However, there are no preset rules defining what components, abstractions, or internal architecture a brand-new module should contain — always propose and align on the architecture, responsibilities, and design of any new module separately (via an Issue or design discussion) before writing its implementation.
- **Physics & Numerical Schemes:**
  - Modifying governing equations, physical models, or numerical discretizations is permitted **only** through an **Issue + linked Pull Request** backed by rigorous justification explaining what is defective in the current equations/scheme and validating the proposed change. Never silently alter physics or numerical methods.

## 4. Code Style, Documentation & File Organization

All code undergoes thorough human review. Readability and clarity are non-negotiable.

### Module & Code Documentation

- **Human-Friendly Tone & Keeping `docs/` Up to Date:**
  - Every module has documentation in `docs/` written in clear, direct, everyday technical English — free of stiff formalism.
  - Before modifying a module, read its corresponding file in `docs/`. After any edit that changes behavior, interfaces, contracts, or cross-module links, update all affected `docs/*.md` files in the same PR so documentation across `docs/` remains mutually consistent and up to date.
  - Write code comments the same way: explain **what** a component does, **why** it exists, **what goes in**, and **what comes out** in plain, concise sentences.
- **Document All Public & Template Interfaces:**
  - Because KRONA relies heavily on templates and generic abstractions, undocumented template parameters quickly become unreadable.
  - Document every class/struct, function, template parameter (`/// @tparam`), parameter (`/// @param`), return value (`/// @return`), and non-obvious detail (`/// @details`), plus inline `//` comments for non-obvious invariants or *why* a choice was made.
- **Preferred Comment & Alignment Style:**
  - Use Doxygen `///` blocks above declarations and aligned `///<` trailing comments on member fields (aligned vertically to the longest member declaration in that block).
  - Reference good example (`include/krona/boundary/context.hpp`):

```cpp
/// @brief Geometry, field indices and time for one face on the boundary of the computational domain.
/// @tparam Real Floating-point type used by the boundary calculation.
/// @details GeometryView::context() builds this object for a condition, profile or transport kernel.
template<class Real>
struct FaceContext {
    LocalIndex face = 0;            ///< Face ID in the local mesh.
    LocalIndex owner = 0;           ///< ID of the adjacent owned cell.
    std::size_t boundary_index = 0; ///< Index in a boundary-only array, starting at the first boundary face.
    std::size_t extended_index = 0; ///< Index in an extended field, after owned and MPI ghost cells.

    // Face centroid and outward unit normal in Cartesian coordinates.
    Real x = 0, y = 0, z = 0;
    Real nx = 0, ny = 0, nz = 0;

    Real distance = 0; ///< Owner-centre-to-face displacement projected onto the outward normal.
    Real area = 0;     ///< Face area for converting a flux density to a flux through the face.
    Real time = 0;     ///< Time supplied by the caller for this evaluation.
};
```

- **Template Contract Documentation + What to Avoid:**
  - The `@tparam` contract block below (from `include/krona/numerics/reconstruction/detail/factors_kernel.hpp`, lines 66–82) is the target style for template contracts. However, notice that its struct member fields (`values`, `stencil`, `checks`, `output`, `limiter`) lack `///<` descriptions — **do not copy that omission**; always document member fields with aligned `///<` comments as well:

```cpp
/// @brief Computes and stores the reconstruction limiter factors for one cell per call.
/// @tparam Real Floating-point type used to compute bounds and factors.
/// @tparam Values Readable values for every base cell and sampled entry.
/// @tparam Stencil Owned rows that supply bounds and the independent list of check points (e.g MeshCellStencil from mesh/cell_stencil.hhpp)
/// @tparam Checks Maps each check point to the unlimited formula and side descriptor.
/// @tparam Output Writable field or pack where the factors are stored by cell and component.
/// @tparam Limiter Rule, such as BarthJespersen, that uses the bounds and a proposed correction
/// to choose a factor between zero and one at a test point.
/// @tparam Coupling Componentwise keeps each component's factor. SharedMinimum uses the
/// smallest factor across components and writes it to every output component.
template <class Real, class Values, class Stencil, class Checks, class Output, class Limiter, class Coupling>
struct PrepareFactors {
    Values values;
    Stencil stencil;
    Checks checks;
    Output output;
    Limiter limiter;
```

### Naming & Cross-Module Consistency

- Keep code style, file names, and data structure names uniform across modules when they serve the same conceptual role.
- Example: adapters/bundles of borrowed mesh and geometry views for kernels are named `StencilData` and placed in `stencil_data.hpp` across modules (e.g., `include/krona/transport/euler/detail/stencil_data.hpp`, `include/krona/transport/viscous/detail/stencil_data.hpp`, `include/krona/transport/scalar/diffusion/detail/stencil_data.hpp`, `include/krona/transport/scalar/convection/detail/stencil_data.hpp`, `include/krona/numerics/reconstruction/mesh/stencil_data.hpp`). Avoid inconsistent outliers (such as `numerics/gradient/detail/data.hpp` for `StencilData`).

### Compiler Warnings & Type Conversions

- **Zero warnings in production modules:** All library and application code (`include/`, `src/`, `apps/`) must compile cleanly with zero warnings (including `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` from `krona_warnings`). Use explicit `static_cast` and well-typed expressions rather than implicit narrowing or warning suppressions.
- **Warnings allowed only in tests:** Compiler warnings are acceptable only inside `tests/`, never in core modules or applications.

### File Size & Granularity

- Keep files small, focused, and logically independent.
- Split distinct responsibilities (e.g., configuration, kernel details, host adapters, validation, status types) into separate headers/source files rather than growing monolithic thousand-line files.

## 5. Git Workflow, Task Categories & Review Process

### Branching & `main` Protection

- **Strict prohibition on pushing to `main`:** Agents must **never** push agent work directly to `main` (and must never push directly to the upstream repository). All changes enter `main` exclusively through Pull Requests reviewed and merged by a human maintainer.
- Always work on a dedicated, descriptively named branch created from an up-to-date `upstream/main` (e.g., `fix/...`, `unify/...`, `refactor/...`, `perf/...`, `docs/...`, `test/...`), push branches to the bot fork (`origin`), and open PRs against `upstream/main`.
- Only fast-forward `origin/main` from `upstream/main` to keep the fork synchronized; never commit work directly onto `main`.

### Incremental Changes

- Break work down into the smallest coherent, self-contained steps.
- Never rewrite multiple independent modules in a single giant commit or PR — work one module at a time.
- If refactoring a single module can be cleanly split into sequential, testable steps, split the commits (or PRs) so every step compiles, passes tests, and is easy to review.

### Workflow by Task Category

1. **Code Unification & Documentation**
   - **Scope:** Adding/improving comments and `docs/`, aligning style, and unifying names of files and equivalent data structures/interfaces across modules.
   - **Not included:** Changing architecture or extracting duplicated code into a new shared module (treat that as *Architecture*, below).
   - **Process:** Open a **Pull Request** directly (no Issue required), with a concise summary of what was unified or documented.

2. **Bug Fixes**
   - **Process:** Open a **Pull Request** directly (no Issue required). Concisely state how to reproduce the bug, its root cause, and how the fix/test verifies it — no filler.

3. **Architecture Improvements & Simplification**
   - **Goal:** Fix structural weaknesses, extract shared abstractions cleanly, or **simplify** the architecture without losing flexibility, quality, or performance. Simpler design with equal or better capability is preferred.
   - **Process:** Open an **Issue first** with clear, concrete arguments explaining why the current architecture is weak or overly complex, how it should be simplified/improved, and the proposed design.
     - If an implementation is ready, link the **Pull Request** to the Issue (`Closes #<id>` / `Refs #<id>`).
     - If the redesign needs maintainer alignment first (or no clear solution is settled yet), open only the **Issue** for discussion before implementing.

4. **Performance Improvements**
   - **Process:** Open an **Issue** explaining why the current implementation is slow (bottleneck analysis) and attach reproducible **before/after measurements** (specifying hardware/backend and configuration) alongside the linked **Pull Request** (`Closes #<id>`). If investigating before implementing, open the Issue with the baseline analysis first and attach the comparison once the PR is ready.

5. **Physics, Numerical Schemes & New Modules**
   - **Physics / numerical changes:** Require an **Issue + linked PR** with rigorous justification of what is wrong with the current equations or discretization.
   - **New modules:** Require prior architectural discussion/alignment (e.g., via an Issue) on what the module should contain and how it should be structured before implementation, while still following all general code-style, documentation, and quality rules in this file.

6. **Other Tasks (e.g., New Tests, Features, Build/Tooling)**
   - **Process:** Open a **Pull Request** directly (or open an Issue first if requirements or cross-module design trade-offs need clarification).

## 6. Building, Testing & Verification

### Resource Limits

- **Build parallelism:** Limit parallel compilation jobs to `--parallel 3` by default (memory and shared host CPU constraints) unless explicitly authorized otherwise.
- **MPI ranks for tests & examples:** Up to **4 MPI ranks** (e.g., 1, 2, or 4 ranks; `tests/` also uses 3-rank suites) are permitted. Run `ctest` sequentially (without `--parallel` across tests) so multi-rank MPI tests do not oversubscribe the machine simultaneously.

### Required Build Configurations

- Configure and build **both** execution spaces for every code change:
  1. **`SERIAL`** (e.g., `build/serial-fp64`, `-DKRONA_EXECUTION_SPACE=SERIAL`)
  2. **`CUDA`** (e.g., `build/cuda-fp64`, `-DKRONA_EXECUTION_SPACE=CUDA`)
- **Workstation (with GPU) vs. GPU-less sandbox:**
  - When a CUDA GPU and driver are available, even `SERIAL` can be built with Kokkos's `nvcc_wrapper` against the unified CUDA-enabled `trilinos-17.2.1` installation.
  - When **no GPU/driver is available** (such as the agent sandbox), Kokkos compiled with `Kokkos_ENABLE_CUDA=ON` aborts in `Kokkos::initialize()` at runtime even for `SERIAL`. In that environment:
    - Build and run **`SERIAL`** (`build/serial-fp64`) against the CPU-only Trilinos prefix (`<deps-install>/trilinos-17.2.1-cpu`, **without** `nvcc_wrapper`).
    - Configure and compile **`CUDA`** (`build/cuda-fp64`) against the CUDA-enabled Trilinos prefix (`<deps-install>/trilinos-17.2.1`, **with** `OMPI_CXX="<deps-install>/trilinos-17.2.1/bin/nvcc_wrapper"`) so all `nvcc` and device-portability checks are still verified at compile time.
- Standard configure pattern (adjust `<deps-install>` to the local environment, e.g., `/usr/local/deps/install`; include `-DCMAKE_CXX_SCAN_FOR_MODULES=OFF` when using CMake >= 3.28 with GCC >= 14 under `nvcc_wrapper`):

```bash
# 1) Runnable CPU build in a GPU-less sandbox (uses trilinos-17.2.1-cpu, no nvcc_wrapper)
cmake -S . -B build/serial-fp64 -G Ninja \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="<deps-install>/trilinos-17.2.1-cpu;<deps-install>/cgns-4.5.2-i64;<deps-install>/kaminpar-3.7.3" \
    -DKRONA_EXECUTION_SPACE=SERIAL \
    -DKRONA_LINALG_BACKEND=TRILINOS \
    -DKRONA_PRECISION_PROFILE=FP64 \
    -DKRONA_LOCAL_INDEX_BITS=32 \
    -DKRONA_GLOBAL_INDEX_BITS=64 \
    -DBUILD_TESTING=ON

cmake --build build/serial-fp64 --parallel 3

# 2) CUDA compile verification (uses CUDA-enabled trilinos-17.2.1 + nvcc_wrapper)
OMPI_CXX="<deps-install>/trilinos-17.2.1/bin/nvcc_wrapper" cmake -S . -B build/cuda-fp64 -G Ninja \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
    -DCMAKE_PREFIX_PATH="<deps-install>/trilinos-17.2.1;<deps-install>/cgns-4.5.2-i64;<deps-install>/kaminpar-3.7.3" \
    -DKRONA_EXECUTION_SPACE=CUDA \
    -DKRONA_LINALG_BACKEND=TRILINOS \
    -DKRONA_PRECISION_PROFILE=FP64 \
    -DKRONA_LOCAL_INDEX_BITS=32 \
    -DKRONA_GLOBAL_INDEX_BITS=64 \
    -DBUILD_TESTING=ON

OMPI_CXX="<deps-install>/trilinos-17.2.1/bin/nvcc_wrapper" cmake --build build/cuda-fp64 --parallel 3
```

- When AmgX is installed in the environment, also cover `-DKRONA_LINALG_BACKEND=AMGX` (adding `<deps-install>/amgx-2.5.0` to `CMAKE_PREFIX_PATH`).
- **Precision scope:** `FP64` is the required baseline verification profile. Checking `MIXED` (or `FP32`) is not required for routine changes unless the change is specific to mixed precision or could affect mixed-precision types/conversions.
- **Warning checks:** Verify that non-test targets (`include/`, `src/`, `apps/`) build with zero compiler warnings (e.g., check with `-DKRONA_WARNINGS_AS_ERRORS=ON` on library/application targets when `BUILD_TESTING=OFF`, or inspect build output for zero warnings outside `tests/`).

### Running Tests (`ctest`) & Examples (`examples/`)

- **CTest (`ctest --test-dir <build-dir> --output-on-failure`):**
  - **Always** run the full CTest suite on the **`SERIAL`** build.
  - Run CTest on the **`CUDA`** build whenever a GPU device is available; when running in a GPU-less environment, compile the `CUDA` build and all its test targets completely, and clearly note that CUDA runtime tests were not executed.
  - **Zero failing tests:** All executed tests must pass. `Skipped` tests are acceptable only when skipped by CTest preconditions (e.g., disabled optional backends or hardware constraints).
- **End-to-End Examples (`examples/`):**
  - Before and after modifying a solver, transport, numerics, or performance-critical module, run relevant cases from `examples/mesh/generation/` and `examples/transport/` (`flow/` or `scalar/`) to verify residual convergence, output correctness, and runtime (on GPU if available, otherwise at minimum on `SERIAL` CPU, using up to 4 MPI ranks).

### Auxiliary Files & Clean Workspace Hygiene

- Keep build directories (`build/`), temporary benchmarks, logs, and helper scripts out of git history (use gitignored paths or external scratch/temp directories). Never commit stray artifacts or environment-specific hacks.

### Mandatory PR Verification Report

Every Pull Request description must explicitly document what was actually verified:
- Which CMake configurations were configured and compiled (`SERIAL`, `CUDA`, `TRILINOS`/`AMGX`, precision profile);
- Exact `ctest` results (passed / skipped counts, and any suite that was compile-only due to missing GPU hardware);
- Which `examples/` cases were run (plus residual and timing comparisons for solver/performance work).

