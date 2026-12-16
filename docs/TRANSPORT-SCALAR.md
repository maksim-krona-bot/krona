# Scalar transport application

`krona_scalar_transport` solves the finite-volume equation

$$\frac{\partial(\rho\phi)}{\partial t} +\nabla\cdot(\rho\mathbf u\phi) -\nabla\cdot(\Gamma\nabla\phi)=s.$$

The app advances one scalar on a static, partitioned 3D mesh. It uses a prescribed velocity, uniform density `rho`, and a uniform isotropic diffusion coefficient `Gamma`. Convection and diffusion can be enabled independently. Steady mode omits the time derivative. The source `s` is specified per unit volume.

To solve a scalar equation from C++, see the [scalar solver API](SOLVER-SCALAR.md).

## Contents

- [1. Run the app](#1-run-the-app)
- [2. Transport TOML](#2-transport-toml)
- [3. Boundary data, initial field, velocity, and source](#3-boundary-data-initial-field-velocity-and-source)
- [4. How the app calls the solver](#4-how-the-app-calls-the-solver)

## 1. Run the app

Build with `KRONA_BUILD_APPLICATIONS=ON` and select `KRONA_LINALG_BACKEND=TRILINOS` or, for CUDA, `AMGX`. Enable `KRONA_ENABLE_CGNS` for the mesh generator and also enable `KRONA_ENABLE_PARTITIONING` for the partitioner. See [BUILD.md](BUILD.md). The transport app reads the partitioner's HDF5 output. Use the same number of MPI ranks for partitioning and solving, and use compatible geometry precision and index widths.

Run these commands from `examples/transport/scalar` with the executables on your `PATH`.

```sh
krona_mesh_generator diffusion/mesh.toml diffusion/mesh.cgns
mpirun -np 2 krona_mesh_partitioner diffusion/mesh.cgns diffusion/mesh.h5
mpirun -np 2 krona_scalar_transport diffusion/mesh.h5 diffusion/transport.toml diffusion/bc.toml \
    --case diffusion -v
```

The [diffusion](../examples/transport/scalar/diffusion/README.md) and [Gaussian advection–diffusion](../examples/transport/scalar/gaussian/README.md) examples include mesh and solver inputs, run commands, and analytical solutions.

| Option | Effect |
| --- | --- |
| `--field <name>` | Selects a scalar from both TOML files. Default `phi`. |
| `--case <name>` | Selects the C++ setup for `custom`, `diffusion`, `gaussian`, `smooth_advection`, `discontinuous_advection`, or `transverse_advection`. Default `custom`. |
| `--outdir <dir>` | Overrides the HDF5 snapshot directory for this run. |
| `-v`, `--verbose` | Prints rank-zero run summaries. |
| `-vv` | Also prints linear iteration counts and accepted steps. |
| `-h`, `--help` | Shows command-line usage. |

Named options also accept `--option=value`.

## 2. Transport TOML

The selected `[scalars.<field>]` table is required. Its subtables are optional. This example enables transient convection, diffusion, and a constant source for `phi`. Use a matching BC file and prescribe a velocity in the C++ setup for a custom run with convection.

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

### Physics and time

| Section | Key | Default and meaning |
| --- | --- | --- |
| `physics` | `density` | `1.0`. Positive uniform density for cell mass and face mass flux. |
| `physics` | `convection`, `diffusion` | Both `true`. Toggle the corresponding contributions. |
| `physics` | `diffusion_coefficient` | `0.01`. Positive when diffusion is enabled. This is `Gamma`. The diffusivity in a constant-density analytical solution is `Gamma / rho`. |
| `time` | `scheme` | `backward_euler`, `bdf2`, or `steady`. Default `backward_euler`. BDF2 starts with one Backward Euler step. |
| `time` | `dt`, `steps` | Positive fixed step size and number of steps from the initial time. Defaults `0.01` and `1`. Omit both for `steady`, which requires an enabled spatial operator. |
| `source` | `type`, `value` | `"constant"` and `0.0`. By default the custom case uses this uniform source density. A C++ source can use the value as a parameter. |

### Spatial schemes

| Section | Key | Default and meaning |
| --- | --- | --- |
| `numerics.gradient` | `method` | `least_squares_face` (default), `green_gauss_cell`, `green_gauss_face`, or `none`. |
| `numerics.gradient` | `interpolation` | `arithmetic` (default) or `auxiliary_weights` for Green–Gauss interior-face values. |
| `numerics.gradient` | `pivot_tolerance` | `1e-12`. Least-squares stencil tolerance in `(0, 1)`. |
| `numerics.convection` | `quadrature` | `centroid` (default) or `gauss`. Applies to convective fluxes on inner and physical faces. |
| `numerics.reconstruction` | `method` | `first_order` (default, donor-cell upwind), `linear` (second-order upwind), `muscl_kappa`, `tvd`, or `quadratic`. |
| `numerics.reconstruction` | `kappa` | `1/3` by default. A number in `[-1, 1]` for `muscl_kappa`. |
| `numerics.reconstruction` | `tvd_limiter` | `van_leer` (default), `minmod`, `superbee`, `monotonized_central`, `van_albada`, or `koren`. Applies to `tvd`. |
| `numerics.reconstruction` | `skew_correction` | `true`. Moves the MUSCL/TVD line estimate to the face centroid using the base cell gradient. TVD scales this term by the slope limiter, capped at one, when the jump is nonzero. |
| `numerics.reconstruction` | `cell_limiter` | `none` (default), `barth_jespersen`, or `venkatakrishnan`. Applies a cell factor to the high-order convective increment. |
| `numerics.reconstruction` | `regularization` | `0.0`. Nonnegative Venkatakrishnan epsilon in units of the scalar. |
| `numerics.diffusion` | `nonorthogonal_correction` | `false`. Adds an explicit correction based on face gradients. Requires diffusion. |
| `numerics.diffusion` | `require_orthogonal`, `orthogonality_tolerance` | Orthogonality is required by default when the correction is disabled. The tolerance defaults to `1e-6` and must lie in `[0, 1)`. |

Linear, MUSCL, TVD and corrected diffusion require a gradient method other than `none`. The default least-squares method needs a nondegenerate 3D stencil. MUSCL and TVD use a one-sided linear trace at outflow with the selected cell factor. Quadratic fits its own derivatives from cell averages and uses the fitted polynomial at outflow.

The [smooth advection](../examples/transport/scalar/smooth_advection/README.md) example measures convergence with quadratic reconstruction. The [discontinuous advection](../examples/transport/scalar/discontinuous_advection/README.md) example measures overshoot and front spreading with and without a limiter. For direct C++ assembly, see the [convection reconstruction example](TRANSPORT-SCALAR-CONVECTION.md#8-reconstruction) and [prepared QUICK weights](NUMERICS-RECONSTRUCTION.md#5-prepare-quick-weights).

The [transverse advection](../examples/transport/scalar/transverse_advection/README.md) example compares the two face integration rules. With `gauss`, the solver prepares the points once and evaluates the velocity and donor trace at each sample. The cell limiter checks the same points. The compact matrix still uses cell-centred donors, with the higher-order increment in the RHS.

### Linear solver and outer iterations

| Section | Key | Default and meaning |
| --- | --- | --- |
| `linear_solver` | `method`, `preconditioner` | `GMRES` and `RELAXATION` (Jacobi by default). The names select a Belos method and an Ifpack2/MueLu preconditioner. Use `NONE` to disable preconditioning. |
| `linear_solver` | `relative_tolerance`, `absolute_tolerance` | `max(1e-8, 20*eps)` and `0`. The relative reference is the norm of the current RHS, or the initial linear residual norm for a zero RHS. |
| `linear_solver` | `maximum_iterations`, `restart_length` | `500` and `50`. Restart length applies to methods with a Krylov restart. |
| `linear_solver` | `verify_residual` | `false`. Enable to recompute the true residual of the frozen linear system after the solve. |
| `outer_iteration` | `iterations`, `relaxation` | `1` and `1`. Each step uses the specified positive number of outer iterations. Relaxation in `(0, 1]` determines how much of the linear update to apply. |

Here `eps` is the larger machine epsilon of `SolverReal` and `StorageReal`. The linear tolerance pair requires `0 <= relative < 1`, `absolute >= 0`, and at least one positive value. GMRES is suitable for the generally nonsymmetric upwind matrix. Choose CG only when the assembled system is symmetric positive definite. See [linear algebra](LINALG.md) for solver details.

For an older configuration, replace `outer_iteration.maximum_iterations` and the two outer tolerances with the desired fixed `outer_iteration.iterations`.

### Output

| Section | Key | Default and meaning |
| --- | --- | --- |
| `output` | `directory` | Use a nonempty path to enable HDF5 field snapshots. The `--outdir` option overrides the path. Relative paths are resolved from the working directory. |
| `output` | `every` | `0` writes only the final field. A positive integer writes every N accepted transient steps and the final step. |

Periodic HDF5 snapshots are named `step_<number>.h5`. A new run starts numbering at 1. A run loaded from a transient snapshot continues its numbering, and `every` applies to those step numbers. Steady and final-only runs write `scalar.h5`. Each [field snapshot](SOLVER-FIELDS.md) contains the owned scalar and records the accepted step, physical time and `dt`. A steady snapshot uses zero for all three. Keep the companion mesh with its decomposition ID and use a fresh output directory when rerunning the case.

To visualize a snapshot, convert it together with its mesh using `krona2cgns.py mesh.h5 --fields step_10.h5 -o step_10.cgns`.

For the analytical cases, the app reports volume-weighted RMS and maximum absolute errors at the final time. Both output formats include `<field>_exact` and `<field>_error` for those cases. The error is the numerical value minus the reference.

In C++, `transport::scalar::parse_config(text, field)` parses existing TOML text locally. `read_config(path, field, comm)` reads the file on rank zero, broadcasts its text, and calls the same parser on every rank. The parser validates the selected scalar's keys, so one file can hold several scalars.

## 3. Boundary data, initial field, velocity, and source

### Boundary conditions

Use the separate scalar BC TOML. Match every labelled mesh patch by `patch_id` and `name`, then supply its `scalar.<field>` table. Handle unlabelled faces in `[unlabelled.scalar.<field>]` when they exist.

```toml
[[boundary_condition]]
patch_id = 0
name = "inlet"

[boundary_condition.scalar.phi]
type = "FIXED_VALUE"
value = "profiles/inlet.csv"
```

A `FIXED_VALUE` can also use a number. A CSV path is resolved against rank zero's working directory. The BC module loads and interpolates the profile at local face centroids during setup. The app uses `FixedValueInflow`, so any boundary face with negative outward mass flux needs a `FIXED_VALUE` for the transported scalar, including faces experiencing backflow. For an impermeable patch, supply an exact zero in the mass-flux provider. See [scalar boundary conditions](BOUNDARY-SCALAR.md) for all BC types and the CSV format.

### Initial field and velocity

Use `[scalars.<field>.initial]` to choose either a uniform `value` or a `snapshot` path. Relative paths are resolved from the working directory. With neither option, the selected case supplies its built-in initial field.

```toml
[scalars.phi.initial]
snapshot = "snapshots/step_10.h5"
```

The snapshot must match the mesh decomposition and contain a one-component float32 or float64 field named `phi` for this example. The app uses `owned_cells` if present and otherwise reads the owned prefix of `cells`. For transient runs, the first new step evaluates the boundary conditions and source at the saved time plus `dt` from the current configuration. With BDF2, the first new step uses Backward Euler to build the second history layer. In steady mode the snapshot supplies the first iterate and boundary profiles use time zero.

With `--case custom`, edit these headers in `apps/scalar_transport` and rebuild:

- In `initial_field.hpp`, return `phi(x, y, z, 0)` from the `Case::custom` branch of `initial_field()`. The app calls it at owned cell centroids. In steady mode, it provides the first iterate.
- In `velocity.hpp`, return the prescribed velocity from `velocity()` at the face centroid or quadrature point and supplied time. `MassFlux` computes `m = rho * area * dot(u, n)` using the local owner-outward normal and the area weight. When a flow solver supplies mass fluxes directly, convection can consume a `FaceMassFlux{view}` indexed by local face ID. Fluxes on MPI interface copies must agree after accounting for their respective normal directions.
- In `analytic_solution.hpp`, enable the custom case in `has_analytic_solution()` and add its formula to `analytic_solution()` if an analytical solution is available. The formula must match the chosen velocity, source, initial data, and BCs.

For example, replace the custom branch in `initial_field()` with a Gaussian centred at `x = 0.5` with standard deviation `0.1`.

```cpp
if (problem == Case::custom) {
    const Real d = (x - static_cast<Real>(0.5)) / static_cast<Real>(0.1);
    return Kokkos::exp(-static_cast<Real>(0.5) * d * d);
}
```

The custom case starts with zero scalar and zero velocity by default. The analytic cases provide complete C++ setups for the bundled source-free transient examples. The smooth, discontinuous and transverse advection cases initialize and compare exact cell averages on axis-aligned hexahedra.

### Volume source

Set `[scalars.<field>.source].value` for a uniform source. To prescribe a source that depends on space or time, edit the `Case::custom` branch of `source_density()` in `apps/scalar_transport/source.hpp`, then rebuild and run with `--case custom`. The function receives the cell centroid, the evaluation time, and the configured value as `uniform`. For example, name the coordinate and time arguments and use this branch:

```cpp
if (problem == Case::custom)
    return uniform * (Real{1} + x) * Kokkos::exp(-time);
```

Return source density per unit volume. `SourceOperator` multiplies it by cell volume. The app supplies the new step time to the source provider. Steady runs use time zero. `SourceOperator` also accepts `transport::scalar::CellSource{view}` for an existing rank-one device array.

## 4. How the app calls the solver

The app loads the partition, prepares the boundary manager and field, and passes its mass flux, diffusion law, source, and cell mass to the C++ solver. It calls `solve_steady()` once for a steady run or `advance()` for each transient step. The solver handles assembly, halo exchanges, and outer iterations. The app handles configuration, initial conditions, reporting, and output.

The [scalar solver guide](SOLVER-SCALAR.md) explains the C++ inputs, when physical boundary slots are needed, and how the implicit system and explicit corrections are assembled.
