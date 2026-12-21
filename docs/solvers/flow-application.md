# Compressible flow application

`krona_flow_solver` runs the steady and transient compressible flow solver for a calorically perfect gas on a partitioned 3D mesh. The default is inviscid Euler flow. Set `enabled = true` in `[flow.transport]` to include laminar viscous stress, viscous work and heat conduction.

Build with `KRONA_BUILD_APPLICATIONS=ON` and select `KRONA_LINALG_BACKEND=TRILINOS` or, for CUDA, `AMGX`. Building the mesh generator and partitioner also requires `KRONA_ENABLE_CGNS=ON` and `KRONA_ENABLE_PARTITIONING=ON`. See [BUILD.md](../getting-started/build.md).

## Contents

- [1. Run](#1-run)
- [2. Configuration](#2-configuration)
- [3. Convergence and output](#3-convergence-and-output)
- [4. Examples](#4-examples)

## 1. Run

```sh
mpirun -np 2 krona_flow_solver mesh-2.h5 flow.toml bc.toml -vv
```

Use the same number of MPI ranks as when partitioning the HDF5 mesh. `flow.toml` defines the initial state, physics and numerical settings. `bc.toml` assigns the physical boundary conditions and can reference CSV profiles. See [BOUNDARY-PHYSICAL.md](../boundary/boundary-physical.md). Resolve relative paths from the working directory. The steady run evaluates boundary profiles at physical time zero.

| Option | Effect |
| --- | --- |
| `--case custom` | Use the configured initial state. This is the default. To define a spatial initializer in C++, edit [initial_field.hpp](../../apps/flow_solver/initial_field.hpp). |
| `--case channel` | Add the built-in pressure perturbation when starting from the configured reference primitives. |
| `--outdir DIRECTORY` | Override the HDF5 snapshot directory for this run. |
| `-v`, `--verbose` | Print the run setup and final summary. |
| `-vv` | Also print the residuals, Krylov iteration count and timings for each iteration. |
| `-h`, `--help` | Show command-line usage. |

## 2. Configuration

Only `[flow.initial]` is required. The application reads the TOML files on rank zero and broadcasts the input.

| Table | Keys and defaults |
| --- | --- |
| `[flow.initial]` | Supply either `snapshot` or positive `pressure` in Pa and `temperature` in K, with optional `velocity` in m/s. Velocity defaults to `[0, 0, 0]`. |
| `[flow.physics]` | `gamma = 1.4`, `gas_constant = 287.05` J/(kg K). |
| `[flow.numerics.convection]` | `flux = "hllc"`. Also accepts `"hll"`, `"rusanov"` and `"roe"`. Set `quadrature = "centroid"` (default) or `"gauss"` for the inviscid residual. |
| `[flow.numerics.reconstruction]` | See [reconstruction](#reconstruction). |
| `[flow.numerics.gradient]` | See [cell gradients](#cell-gradients). |
| `[flow.transport]` | `enabled = false`. See [molecular transport](#molecular-transport). |
| `[flow.time]` | `scheme = "steady"` by default. For `"backward_euler"` or `"bdf2"`, `dt = 0.01` s and `steps = 1` by default. Omit `dt` and `steps` for steady runs. |
| `[flow.pseudo_time]` | `cfl = 1.0`, `relaxation = 1.0`, `iterations = 200`, `relative_tolerance = 1e-8`, `absolute_tolerance = 1e-8`. The CFL must be positive and relaxation must be in `(0, 1]`. The older key `maximum_iterations` is accepted in place of `iterations`. |
| `[flow.linear_solver]` | `method = "GMRES"`, `preconditioner = "RELAXATION"`, `relative_tolerance = 1e-6`, `absolute_tolerance = 0`, `maximum_iterations = 100`, `restart_length = 30`, `verify_residual = false`. See [LINALG.md](../linalg/linalg.md). |
| `[flow.output]` | Set `directory` to enable HDF5 snapshots. Omit it to leave output off unless `--outdir` is passed. `every = 0` writes only the final state. A positive value writes every N accepted physical steps plus the final state. |

### Initial field from a snapshot

```toml
[flow.initial]
snapshot = "results/euler.h5"
```

Use a [KRONA field snapshot](../io/solver-fields.md) with the same decomposition ID as the mesh. The application loads owned values of `pressure`, `velocity` (three Cartesian components), and `temperature` from float32 or float64 datasets. It accepts either `owned_cells` or the owned prefix of `cells`, with `owned_cells` preferred. Density, momentum, and total energy density are reconstructed using the configured gas model. The initial snapshot supplies the owned field. The solver fills ghost and boundary values when preparing the first residual.
In a transient run, a transient snapshot supplies its step index and physical time. The new `steps` and `dt` control the duration added from that point. Starting from steady output starts at step and time zero. A snapshot supplies one accepted layer, so a restarted BDF2 run uses Backward Euler on the first new step.

### Reconstruction

Set `method` in `[flow.numerics.reconstruction]`.

| Value | Interior face profile |
| --- | --- |
| `"first_order"` | Piecewise constant. This is the default. |
| `"linear"` | Linear extrapolation from each cell centre to the integration point. |
| `"muscl_kappa"` | Line-based MUSCL. `kappa` defaults to one third and accepts values in `[-1, 1]`. |
| `"tvd"` | Line-based TVD. `tvd_limiter` defaults to `"van_leer"` and also accepts `"minmod"`, `"superbee"`, `"monotonized_central"`, `"van_albada"` and `"koren"`. |
| `"quadratic"` | Fits a quadratic polynomial to each primitive variable using one shared least-squares stencil per cell. |

For MUSCL and TVD, `skew_correction` defaults to `true`, which moves the line-based reconstruction to the integration point. On physical faces, linear and MUSCL extrapolate from the owner cell, TVD uses the owner-cell value, and quadratic evaluates its fitted polynomial. Set `cell_limiter = "barth_jespersen"` to limit reconstruction increments component by component. The default `cell_limiter = "none"` leaves cell limiting off. TVD still uses its slope-ratio limiter.

To try the quadratic scheme in the [channel example](../../examples/transport/flow/channel), use:

```toml
[flow.numerics.convection]
flux = "hllc"
quadrature = "gauss"

[flow.numerics.reconstruction]
method = "quadratic"
cell_limiter = "barth_jespersen"
```

With `-v`, the application reports how many cells use constant, linear and quadratic fits.

For the formulas and the order of field preparation in C++, see [reconstruction](../numerics/numerics-reconstruction.md#1-formulas-and-their-inputs) and the [Euler example](../transport/transport-euler.md#3-higher-order-reconstruction-and-quadrature).

With `quadrature = "gauss"`, the solver evaluates the inviscid numerical flux and checks the cell limiter at each quadrature point. The compact boundary Jacobian evaluates the interior trace at the centroid using the same cell limiter factors as the residual. Viscous fluxes retain their usual integration. The app samples CSV boundary parameters once per face at its centroid and uses those parameter values at all quadrature points on that face.

### Cell gradients

Viscous runs and the linear, MUSCL and TVD reconstructions use the standalone gradient operator. Configure it in `[flow.numerics.gradient]`. Quadratic convection fits its own gradients and Hessians.

| Key | Options and defaults |
| --- | --- |
| `method` | `"least_squares_face"` by default. Also accepts `"green_gauss_cell"` and `"green_gauss_face"`. Least-squares stencils must span three dimensions. |
| `interpolation` | For Green–Gauss, use `"arithmetic"` (default) or `"auxiliary_weights"`. The application prepares the geometric face weights when needed. |
| `pivot_tolerance` | Relative Cholesky pivot threshold for least squares. Default `1e-12`, with range `(0, 1)`. |

### Molecular transport

Set these options in `[flow.transport]` for a viscous run.

| Key | Options and defaults |
| --- | --- |
| `viscosity` | `"constant"` (default) or `"sutherland"`. |
| `dynamic_viscosity` | For `"constant"`. Default `1.8e-5` Pa s. |
| `reference_viscosity`, `reference_temperature`, `sutherland_temperature` | For `"sutherland"`. Defaults `1.716e-5` Pa s, `273.15` K and `110.4` K. |
| `bulk_viscosity` | Bulk viscosity for either model. Default `0` Pa s. |
| `conductivity` | `"constant_prandtl"` (default) or `"constant"`. |
| `prandtl` | For `"constant_prandtl"`, the conductivity is `lambda = mu*cp/Pr`. Default `0.72`. |
| `thermal_conductivity` | For `"constant"`. Default `0.025` W/(m K). |

## 3. Convergence and output

The steady stopping test uses the global L2 norm of the integrated spatial residual. Transient steps use the norm of the full spatial and physical-time residual. The absolute and relative tolerances come from `[flow.pseudo_time]`, with the relative tolerance measured against the initial residual of that solve or physical step. A transient step reaching its pseudo-time iteration limit is accepted and advances the history. Verbose output identifies the actual scheme and the stopping reason for each accepted step. The tolerances in `[flow.linear_solver]` apply to each linear correction solve.

With `-vv`, the app also prints one global L2 norm per equation and the slowest rank's time in milliseconds for each phase. Set `[flow.linear_solver].verify_residual = true` to also report the global true linear residual. The final evaluation reports only field preparation and residual assembly because it performs no correction. See [SOLVER-FLOW.md](solver-flow.md) for the iteration algorithm, timing details and C++ interface.

With `[flow.output].directory` or `--outdir` set, the app writes `euler.h5` for inviscid runs or `navier_stokes.h5` for viscous runs. The [field snapshot](../io/solver-fields.md) contains owned density, pressure, temperature and three-component velocity. In steady mode it records the number of pseudo-time updates and uses zero physical time and `dt`. Transient snapshots record the accepted physical step number, its absolute time and `dt`. With `every > 0`, transient files are named `step_<number>.h5`. After a restart, numbering continues from the saved physical step. Keep the companion mesh with its decomposition ID. Each snapshot takes a new file path, so use a fresh output directory when rerunning the case.

To visualize a snapshot, convert it together with its mesh using `krona2cgns.py mesh.h5 --fields euler.h5 -o euler.cgns`.

If the pseudo-time update limit is reached before convergence, the application writes the latest state when output is enabled. If a linear solve fails to converge, the MPI job aborts before final output.

## 4. Examples

Each case under `examples/transport/flow` supplies `mesh.toml`, `flow.toml` and `bc.toml`. From the selected case directory, generate and partition its mesh with the KRONA executables on your `PATH`. For a two-rank run:

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh-2.h5
```

Then run the command for that case from the same directory.

| Case | Run command | What to look for |
| --- | --- | --- |
| [channel](../../examples/transport/flow/channel) | `mpirun -np 2 krona_flow_solver mesh-2.h5 flow.toml bc.toml --case channel -vv` | A 5% pressure perturbation is convected out of the supersonic channel. |
| [unsteady channel](../../examples/transport/flow/channel/flow_unsteady.toml) | `mpirun -np 2 krona_flow_solver mesh-2.h5 flow_unsteady.toml bc.toml --case channel -v` | BDF2 advances the pressure perturbation and writes periodic snapshots. |
| [forward_step](../../examples/transport/flow/forward_step/README.md) | `mpirun -np 2 krona_flow_solver mesh-2.h5 flow.toml bc.toml -v` | Mach 3 flow forms transient shocks at the step and tunnel walls. |
| [wedge](../../examples/transport/flow/wedge) | `mpirun -np 2 krona_flow_solver mesh-2.h5 flow.toml bc.toml -v` | Mach 3 flow over a ramp forms an oblique shock. |
| [conduction](../../examples/transport/flow/conduction) | `mpirun -np 2 krona_flow_solver mesh-2.h5 flow.toml bc.toml -vv` | The gas approaches a linear temperature profile between the 300 K and 320 K plates. |
| [heated_cavity](../../examples/transport/flow/heated_cavity/README.md) | `mpirun -np 2 krona_flow_solver mesh-2.h5 flow.toml bc.toml -vv` | A moving hot lid drives laminar recirculation. The default mesh has 262,144 cells and the case uses limited linear reconstruction. Output is disabled in its TOML. |

To change the rank count, partition again and use the new rank count and HDF5 path in the solver command.
