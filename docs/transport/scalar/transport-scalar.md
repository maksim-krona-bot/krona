# Scalar transport core and application

`krona::transport::scalar` provides the shared assembly views, diagnostics, and TOML configuration parser used by the scalar transport operators, plus the `krona_scalar_transport` command-line solver.

The solved finite-volume equation is

$$\frac{\partial(\rho\phi)}{\partial t} + \nabla\cdot(\rho\mathbf u\phi) - \nabla\cdot(\Gamma\nabla\phi) = s.$$

`krona_scalar_transport` runs on a static, partitioned 3D mesh with a prescribed velocity, uniform density `rho`, and uniform isotropic diffusion coefficient `Gamma`. Convection and diffusion can be enabled independently, steady mode omits the time derivative, and `s` is a source per unit volume.

Related guides: [scalar solver API](../../solvers/solver-scalar.md), [convection](transport-scalar-convection.md), [diffusion](transport-scalar-diffusion.md), [volume source](transport-source.md), and [time integration](../transport-transient.md).

## Contents

- [1. Core C++ headers](#1-core-c-headers)
- [2. Run the app](#2-run-the-app)
- [3. Transport TOML](#3-transport-toml)
- [4. Boundary data, initial field, velocity, and source](#4-boundary-data-initial-field-velocity-and-source)
- [5. How the app calls the solver](#5-how-the-app-calls-the-solver)

## 1. Core C++ headers

| Header | What it provides |
| --- | --- |
| `transport/scalar/system_view.hpp` | `MatrixView` (matrix coefficients + entry map) and `SystemView` (matrix coefficients + owned RHS + entry map) for additive assembly. |
| `transport/scalar/assembly.hpp` | `make_matrix_view()` and `make_system_view()` adapters that open native writable CSR entries or one diagonal component of BSR blocks from a KRONA matrix/vector sharing the assembly graph. |
| `transport/scalar/diagnostic_group.hpp` | `DiagnosticGroup` error flags for source, diffusion, boundary, correction, mass flux, inflow, reconstruction, and target updates, plus the informational `HasAnchor` flag. |
| `transport/scalar/status.hpp` | `AssemblyStatus<Exec>` alias and `has_local_diffusion_anchor(report)` to read whether a local diffusive boundary has a positive owner coefficient. |
| `transport/scalar/config.hpp` | `Configuration` and option structs, plus `parse_config(text, field)` (local) and `read_config(file, field, comm)` (read on rank 0, broadcast, parse everywhere). |
| `transport/scalar/source.hpp` | Convenience header for `SourceOperator` and its built-in providers (see [TRANSPORT-SOURCE.md](transport-source.md)). |

Use `Configuration::needs_gradients()` to check whether a standalone gradient operator is required, and `Configuration::needs_boundary_samples()` to check whether the scalar field needs physical-face slots.

`AssemblyStatus` checks all error flags in `DiagnosticGroup` through `mpi::require`. `HasAnchor` is informational only and never fails `check()`.

## 2. Run the app

Configure with `KRONA_BUILD_APPLICATIONS=ON` and select `KRONA_LINALG_BACKEND=TRILINOS` or, for CUDA, `AMGX`. Enable `KRONA_ENABLE_CGNS` for the mesh generator and `KRONA_ENABLE_PARTITIONING` for the partitioner (see [BUILD.md](../../getting-started/build.md)).

Partition and solve with the **same number of MPI ranks**, compatible geometry precision, and compatible index widths. Run these commands from `examples/transport/scalar` with the executables on `PATH`:

```sh
krona_mesh_generator diffusion/mesh.toml diffusion/mesh.cgns
mpirun -np 2 krona_mesh_partitioner diffusion/mesh.cgns diffusion/mesh.h5
mpirun -np 2 krona_scalar_transport diffusion/mesh.h5 diffusion/transport.toml diffusion/bc.toml \
    --case diffusion -v
```

Ready-to-run cases with analytical solutions: [diffusion](../../../examples/transport/scalar/diffusion/README.md), [Gaussian advection–diffusion](../../../examples/transport/scalar/gaussian/README.md), [smooth advection](../../../examples/transport/scalar/smooth_advection/README.md), [discontinuous advection](../../../examples/transport/scalar/discontinuous_advection/README.md), and [transverse advection](../../../examples/transport/scalar/transverse_advection/README.md).

| Option | Effect |
| --- | --- |
| `--field <name>` | Selects `[scalars.<name>]` in both TOML files. Default `phi`. |
| `--case <name>` | C++ setup: `custom`, `diffusion`, `gaussian`, `smooth_advection`, `discontinuous_advection`, or `transverse_advection`. Default `custom`. |
| `--outdir <dir>` | Overrides `output.directory` for this run. |
| `-v`, `--verbose` | Prints rank-zero run summaries. |
| `-vv` | Also prints linear iteration counts and accepted steps. |
| `-h`, `--help` | Prints usage and exits. |

Named options accept both `--option value` and `--option=value`. Use `--` before positional paths that start with `-`.

## 3. Transport TOML

`[scalars.<field>]` is required; all of its subtables are optional. Unknown keys are rejected. Other scalars and unrelated top-level tables are ignored, so one file can hold multiple fields.

```toml
[scalars.phi.physics]
density = 1.0
convection = true
diffusion = true
diffusion_coefficient = 0.002

[scalars.phi.initial]
value = 0.0

[scalars.phi.time]
scheme = "bdf2"
dt = 0.01
steps = 50

[scalars.phi.numerics.gradient]
method = "green_gauss_cell"
interpolation = "auxiliary_weights"

[scalars.phi.numerics.reconstruction]
method = "tvd"
tvd_limiter = "van_leer"
skew_correction = true

[scalars.phi.numerics.diffusion]
nonorthogonal_correction = true

[scalars.phi.source]
value = 0.1

[scalars.phi.outer_iteration]
iterations = 3

[scalars.phi.output]
directory = "snapshots"
every = 10
```

### Physics, initial data, time, and source

| Section | Key | Default and rules |
| --- | --- | --- |
| `physics` | `density` | `1.0`. Must be positive. Used for cell mass and face mass flux. |
| `physics` | `convection`, `diffusion` | Both `true`. Enable each operator independently. |
| `physics` | `diffusion_coefficient` | `0.01`. Coefficient `Gamma`. Must be nonnegative, and strictly positive when `diffusion = true`. In constant-density analytical solutions, diffusivity is `Gamma / rho`. |
| `initial` | `value` | Optional uniform starting value. Mutually exclusive with `snapshot`. |
| `initial` | `snapshot` | Optional HDF5 snapshot path. Mutually exclusive with `value`. |
| `time` | `scheme` | `backward_euler` (default), `bdf2`, or `steady`. BDF2 starts with one Backward Euler step. |
| `time` | `dt`, `steps` | `0.01` and `1` (both positive). Forbidden when `scheme = "steady"`; steady mode requires convection or diffusion to be enabled. |
| `source` | `type`, `value` | `"constant"` (only accepted value) and `0.0`. Uniform source per unit volume; a custom C++ source receives `value` as its `uniform` parameter. |

### Spatial schemes

| Section | Key | Default and rules |
| --- | --- | --- |
| `numerics.gradient` | `method` | `least_squares_face` (default), `green_gauss_cell`, `green_gauss_face`, or `none`. Least-squares needs a nondegenerate 3D stencil. |
| `numerics.gradient` | `interpolation` | `arithmetic` (default) or `auxiliary_weights` for Green–Gauss interior-face values. |
| `numerics.gradient` | `pivot_tolerance` | `1e-12`, in `(0, 1)`. |
| `numerics.convection` | `quadrature` | `centroid` (default) or `gauss`. `gauss` requires `convection = true`. |
| `numerics.reconstruction` | `method` | `first_order` (default, donor-cell upwind), `linear`, `muscl_kappa`, `tvd`, or `quadratic`. Any choice other than `first_order` requires `convection = true`. |
| `numerics.reconstruction` | `kappa` | `1/3`, in `[-1, 1]`. Allowed only with `method = "muscl_kappa"`. |
| `numerics.reconstruction` | `tvd_limiter` | `van_leer` (default), `minmod`, `superbee`, `monotonized_central`, `van_albada`, or `koren`. Allowed only with `method = "tvd"`. |
| `numerics.reconstruction` | `skew_correction` | `true`. Shifts MUSCL/TVD face estimates to the centroid using the donor gradient (TVD scales it by the slope limiter, capped at 1, when the jump is nonzero). Allowed only with `muscl_kappa` or `tvd`. |
| `numerics.reconstruction` | `cell_limiter` | `none` (default), `barth_jespersen`, or `venkatakrishnan`. Requires a reconstruction method other than `first_order`. |
| `numerics.reconstruction` | `regularization` | `0.0`, nonnegative (units of the scalar). Allowed only with `cell_limiter = "venkatakrishnan"`. |
| `numerics.diffusion` | `nonorthogonal_correction` | `false`. Requires `diffusion = true`. |
| `numerics.diffusion` | `require_orthogonal` | Defaults to `!nonorthogonal_correction` (`true` when uncorrected). |
| `numerics.diffusion` | `orthogonality_tolerance` | `1e-6`, in `[0, 1)`. |

Key interactions:

- `linear`, `muscl_kappa`, `tvd`, and `nonorthogonal_correction = true` require `numerics.gradient.method != "none"`.
- `quadratic` fits its own cell polynomials from cell averages and uses them at outflow; it does not use the standalone gradient operator.
- With `quadrature = "gauss"`, velocity, donor trace, and cell limiters are evaluated at the prepared face quadrature points. The implicit matrix remains donor-cell upwind, with higher-order increments on the RHS.
- Analytic cases (`--case` other than `custom`) require transient mode and `source = 0`. `diffusion` requires diffusion only, `gaussian` requires convection, and the three advection pulse cases require convection only.

### Linear solver and outer iterations

| Section | Key | Default and rules |
| --- | --- | --- |
| `linear_solver` | `method`, `preconditioner` | `GMRES` and `RELAXATION` (Jacobi by default). Names select a Belos solver and Ifpack2/MueLu preconditioner (`NONE` disables preconditioning). Use CG only for symmetric positive definite systems. |
| `linear_solver` | `relative_tolerance`, `absolute_tolerance` | `max(1e-8, 20 * eps)` and `0`, where `eps = max(eps(SolverReal), eps(StorageReal))`. Requires `0 <= relative < 1`, `absolute >= 0`, and at least one nonzero value. |
| `linear_solver` | `maximum_iterations`, `restart_length` | `500` and `50` (both positive). |
| `linear_solver` | `verify_residual` | `false`. Recomputes the true residual of the frozen linear system after solving. |
| `outer_iteration` | `iterations`, `relaxation` | `1` (positive) and `1.0` in `(0, 1]`. Fixed number of outer passes per step and under-relaxation factor for each linear update. |

See [LINALG.md](../../linalg/linalg.md) for solver and preconditioner details.

### Output

| Section | Key | Default and rules |
| --- | --- | --- |
| `output` | `directory` | Optional. If present in TOML, must be nonempty; `--outdir` overrides it. Relative paths resolve from the working directory. |
| `output` | `every` | `0` (nonnegative). `0` writes only the final field (`scalar.h5`). A positive `N` writes `step_<number>.h5` every `N` accepted transient steps and at the final step. |

New transient runs start step numbering at `1`; runs resumed from a snapshot continue its step number, and `every` applies to those numbers. Steady runs always write `scalar.h5` with step, time, and `dt` set to zero. See [SOLVER-FIELDS.md](../../io/solver-fields.md) for the HDF5 layout.

To convert a snapshot for visualization:

```sh
krona2cgns.py mesh.h5 --fields step_10.h5 -o step_10.cgns
```

For analytical cases, the app prints volume-weighted RMS and max-absolute (`Linf`) errors at the final time and adds `<field>_exact` and `<field>_error` (numerical minus exact) to the snapshots. For `discontinuous_advection`, it also reports pulse bounds, undershoot, overshoot, and transition volume percentage.

## 4. Boundary data, initial field, velocity, and source

### Boundary conditions

Supply a separate scalar BC TOML matching every labelled mesh patch by `patch_id` and `name` with its `scalar.<field>` table. Include `[unlabelled.scalar.<field>]` when the mesh has unlabelled boundary faces.

```toml
[[boundary_condition]]
patch_id = 0
name = "inlet"

[boundary_condition.scalar.phi]
type = "FIXED_VALUE"
value = "profiles/inlet.csv"
```

CSV paths resolve from rank zero's working directory and are interpolated at local face centroids during setup. Because the app uses `FixedValueInflow`, any boundary face with inward mass flux (including backflow) needs `FIXED_VALUE`; supply an exact zero mass flux on impermeable patches. See [BOUNDARY-SCALAR.md](../../boundary/boundary-scalar.md) for all BC types and the CSV format.

### Initial field

In `[scalars.<field>.initial]`, set either `value` (uniform) or `snapshot` (HDF5 path):

```toml
[scalars.phi.initial]
snapshot = "snapshots/step_10.h5"
```

The snapshot must match the mesh decomposition and contain a one-component `float32` or `float64` field named `<field>` (`owned_cells` if present, otherwise the owned prefix of `cells`). When resuming a transient run, the first new step evaluates BCs and sources at `saved_time + dt`; BDF2 takes one Backward Euler step first. In steady mode, the snapshot is just the initial guess and BCs use time zero.

### Custom case hooks

With `--case custom`, edit these headers in `apps/scalar_transport/` and rebuild:

- `initial_field.hpp` — return `phi(x, y, z, 0)` from the `Case::custom` branch of `initial_field()` (evaluated at owned cell centroids; defaults to `0`).
- `velocity.hpp` — return velocity from `velocity()` at the face centroid or quadrature point and time (defaults to `0`). `MassFlux` computes `m = rho * area * dot(u, n)`.
- `source.hpp` — return source density per unit volume from the `Case::custom` branch of `source_density()` (defaults to `uniform`). `SourceOperator` multiplies by cell volume; transient runs pass the new step time, steady runs pass `0`.
- `analytic_solution.hpp` — optionally enable `Case::custom` in `has_analytic_solution()` and implement `analytic_solution()`.

Example `source_density()` customization:

```cpp
if (problem == Case::custom)
    return uniform * (Real{1} + x) * Kokkos::exp(-time);
```

## 5. How the app calls the solver

`krona_scalar_transport` loads the mesh partition, prepares the boundary manager and scalar field, and passes its mass flux, isotropic diffusion law, source, and uniform cell mass to `solvers::scalar::Solver`. It calls `solve_steady()` once in steady mode or `advance()` for each transient step. The solver owns assembly, halo exchanges, outer iterations, and history; the app owns configuration, initialization, error reporting, and snapshots. See [SOLVER-SCALAR.md](../../solvers/solver-scalar.md) for the C++ solver API.
