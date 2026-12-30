# Incompressible SIMPLE solver

`krona::solvers::incompressible::SimpleSolver` solves the constant-density incompressible Navier-Stokes equations with a segregated SIMPLE loop on a static, partitioned 3D mesh. `ThermalCoupling` adds an optional constant-$c_p$ energy equation by reusing [`solvers::scalar::Solver`](solver-scalar.md).

Include `<krona/solvers/incompressible/solver.hpp>` and link `krona::solver_incompressible` in a build with Trilinos enabled. For the underlying kernels and sign conventions, see [incompressible transport](../transport/transport-incompressible.md).

## Contents

- [1. Ownership and inputs](#1-ownership-and-inputs)
- [2. Options and MPI tags](#2-options-and-mpi-tags)
- [3. Steady and transient setup](#3-steady-and-transient-setup)
- [4. One SIMPLE iteration](#4-one-simple-iteration)
- [5. Convergence, diagnostics, and output state](#5-convergence-diagnostics-and-output-state)
- [6. Thermal coupling](#6-thermal-coupling)
- [7. Command-line application](#7-command-line-application)

## 1. Ownership and inputs

`SimpleSolver` owns the momentum and pressure-correction CSR matrices, Krylov solvers, workspaces for residuals, pressure correction and reconstruction, halo exchanges and transient history. It updates five caller-owned fields in place.

| Field | View type | Layout |
| --- | --- | --- |
| `velocity` | `VelocityField` | Three components per extended row. |
| `pressure` | `PressureField` | One component per extended row. |
| `grad_u` | `VelocityGradient` | Three xyz triples per extended row. |
| `grad_p` | `PressureGradient` | One xyz triple per extended row. |
| `mass_flux` | `MassFlux` | One signed mass flow rate per local face. |

Allocate the first four fields independently with `FieldLocation::CellExtnd` and `boundary.required_field_size()` rows. Each contains owned cells, MPI ghosts and a slot for each boundary face in that order. The solver initializes both gradient fields to zero. Pass the fifth field at `FieldLocation::Face`. The first flow solve or history initialization sets its values. After a pressure correction the field contains the conservative flux, including the Rhie–Chow corrections. Reading a boundary velocity and multiplying by density and area cannot generally recover it.

`Real` (default `ComputeReal`) controls transport, Rhie-Chow, and time arithmetic and must match the physical boundary manager's `real_type`. `Storage` (default `StorageReal`) controls the stored velocity, pressure, flux, diffusivity, and gradient arrays. Matrices, RHS vectors, linear solutions, and residuals use `SolverReal`.

Keep the mesh storage, `CellFaces` connectivity, auxiliary geometry cache, halo plan, communicator, and all field allocations alive for the life of the solver. Use a finalized [physical boundary manager](../boundary/boundary-physical.md) built on the same mesh, `Real`, and execution instance.

- Attach grouped faces, `FaceCells`, `CellGeometry`, `FaceGeometry`, `MeshData::Halo`, and complete owned `CellFaces`.
- Attach the auxiliary metrics required by `options.gradient` (see [gradients](../numerics/numerics-gradient.md)) and `options.diffusion_geometry`.
- On nonorthogonal meshes, set `options.nonorthogonal_correction = true` and `options.diffusion_geometry.require_orthogonal = false`.
- The solver assumes constant density ($\mathrm d\rho/\mathrm dt = 0$) and a single connected mesh domain.

## 2. Options and MPI tags

Construct `Options` directly or copy the numerical controls from a
[flow configuration](../transport/transport-incompressible.md#8-flow-configuration).
The `krona::solver_incompressible` target links the configuration reader.

```cpp
#include <krona/transport/incompressible/config.hpp>
#include <krona/solvers/incompressible/options.hpp>

namespace inc = krona::transport::incompressible;
namespace si = krona::solvers::incompressible;
const auto config = inc::read_config("flow.toml", comm);
const si::Options options = si::make_options(config);
```

The copy includes both linear solvers and all halo tags. The caller uses
`config.dynamic_viscosity` and `config.body_force` to construct providers
and handles `config.initial`, `config.steps` and `config.output` separately.

Key fields of `krona::solvers::incompressible::Options`:

| Field | Default | Meaning |
| --- | --- | --- |
| `density` | `1.0` | Constant positive fluid density $\rho$. |
| `convection` | `true` | Enable momentum convection (centroid quadrature only). |
| `transpose_viscous` | `false` | Add explicit $\nabla\cdot(\tau - \mu\nabla\mathbf u)$ (useful for variable viscosity). |
| `bulk_viscosity` | `0.0` | Bulk viscosity $\zeta \ge 0$ for the full stress. Coupled runs always use the full stress. |
| `nonorthogonal_correction` | `false` | Apply explicit nonorthogonal diffusion corrections to momentum and $p'$. |
| `nonorthogonal_correctors` | `0` | Extra Poisson RHS passes when `nonorthogonal_correction` is true (`poisson_passes() = 1 + nonorthogonal_correctors`). |
| `diffusion_geometry` | default | Distance and orthogonality checks for diffusion stencils. |
| `gradient` | default | Cell gradient method shared by pressure and velocity derivatives. |
| `reconstruction` | default (`Upwind`) | Momentum convection scheme (`Linear`, `MusclKappa` with $|\kappa|\le 1$, `Tvd`, or `Quadratic`) and cell limiter (`None`, `BarthJespersen`, or `Venkatakrishnan`). |
| `time_scheme`, `time_step` | `Steady`, `0.01` | `Steady`, `BackwardEuler`, or `Bdf2` with fixed physical step size $\Delta t > 0$. |
| `velocity_relaxation` | `0.7` | Implicit Patankar under-relaxation $\alpha_u \in (0, 1]$. |
| `pressure_relaxation` | `0.3` | Pressure update under-relaxation $\alpha_p \in (0, 1]$. |
| `max_iterations` | `200` | Maximum SIMPLE iterations per steady solve or transient step. |
| `momentum_tolerance`, `continuity_tolerance` | `1e-8`, `1e-8` | Relative stopping targets for delta-form momentum and pre-correction continuity residuals. |
| `absolute_tolerance` | `0.0` | Absolute floor combined via `max(abs_tol, rel_tol * ref)`. |
| `transient_rhie_chow_lag` | `true` | Include Choi/Majumdar transient history lag in Rhie-Chow fluxes. |
| `extrapolate_inlet_pressure` | `true` | Linearly extrapolate static `p` to `VelocityInlet` slots when using the default pressure projection. |
| `compatibility` | default | Pure-Neumann compatibility tolerances and failure policy. |
| `momentum_linear` | `FGMRES` + `RELAXATION` | [Linear solver](../linalg/linalg.md) settings for the shared momentum CSR matrix. |
| `pressure_linear` | `CG` + `AMG` | Linear solver settings for the SPD pressure-correction CSR matrix. |

The solver uses 8 separate halo exchanges. All tags must be nonnegative and pairwise distinct:

| Field | Default tag | Exchanges |
| --- | --- | --- |
| `velocity_tag` | `91` | `(u_x, u_y, u_z)` |
| `pressure_tag` | `92` | `p` |
| `pressure_correction_tag` | `93` | `p'` |
| `diffusivity_tag` | `94` | `d_P` |
| `pressure_gradient_tag` | `95` | `grad(p)` |
| `pressure_correction_gradient_tag` | `96` | `grad(p')` across nonorthogonal passes |
| `velocity_derivative_tag` | `97` | `grad(u)`, quadratic fits, and cell limiters |
| `pressure_pin_tag` | `98` | Pure-Neumann pin mask setup |

Helper queries on `Options`: `reconstructs()`, `poisson_passes()`, and `mpi_tags()`.

## 3. Steady and transient setup

Initialize the owned cells of `velocity` and `pressure` before calling the solver. All setup, `solve_steady()`, and `advance()` calls are blocking and collective — run them in the same order on every rank.

```cpp
#include <krona/solvers/incompressible/solver.hpp>

namespace si = krona::solvers::incompressible;
namespace tp = krona::transport;

si::Options options;
options.density = 1.0;
options.velocity_relaxation = 0.7;
options.pressure_relaxation = 0.3;

krona::fields::FieldStorage<krona::StorageReal, 1, Exec> mass_flux(
    "mass_flux", host.n_faces, krona::fields::FieldLocation::Face, exec);
si::SimpleSolver<Exec, Real> solver(
    host, mesh, connectivity, geometry, halo_plan,
    velocity.view(), pressure.view(), grad_u.view(), grad_p.view(), mass_flux.view(), options, comm, exec);

const tp::UniformCoefficient<Real> mu{Real{0.01}};
const auto result = solver.solve_steady(boundary, mu);
```

- **Viscosity provider:** any face dynamic viscosity provider ($\mu \ge 0$) accepted by `DiffusionOperator`, `add_momentum_boundary_async()`, and `add_transpose_viscous_async()` (constant, cell-interpolated, or face-valued).
- **Optional `body_force`:** third argument to `solve_steady()` or `advance()`. Pass a device-callable returning `math::Vector3<...>` per owned cell (defaults to zero).
- **Optional `pressure_boundary`:** fourth argument to `solve_steady()` or `advance()`. Pass a finalized `boundary::scalar::Manager` or `PressureProjectionView` to override how physical `p` face slots are filled (for example, `NormalGradient{rho * dot(g, n)}` under gravity). When supplied, `extrapolate_inlet_pressure` is skipped so your patch bindings stay intact. The pressure-correction solve for `p'` always uses `pressure_correction_boundary_view(boundary)`.
- **Mass flux initialization:** `solve_steady()` automatically exchanges velocity ghosts and runs `initialize_mass_flux()` if needed. Call `reset_mass_flux()` after manually overwriting `velocity` if you want the next steady solve to reinitialize `mass_flux` from it.

For [steady RANS or transient URANS](solver-turbulence.md), pass `CoupledTransport{equation, patches}` in place of the viscosity provider. The equation supplies the effective face viscosity.

### Transient stepping

Set `options.time_scheme` to `BackwardEuler` or `Bdf2` and `options.time_step > 0`. Call `initialize_history(boundary, initial_time)` once, then call `advance()` per step. Use `next_time()` to bind time-dependent viscosity or body-force providers before calling `advance()`.

```cpp
options.time_scheme = krona::transport::scalar::TimeScheme::Bdf2;
options.time_step = 0.01;
// ... construct solver ...
solver.initialize_history(boundary, Real{0});

for (int step = 0; step < num_steps; ++step) {
    const auto t = solver.next_time();
    const auto res = solver.advance(boundary, make_viscosity(t), make_force(t));
    // res.time is the accepted time; res.scheme is BackwardEuler on step 0, then Bdf2.
}
```

- `Bdf2` uses `BackwardEuler` on the first step (`hist_size == 1`), then switches to `Bdf2` once two accepted levels are stored.
- `initialize_history()` and each accepted step store both `velocity` (owned + ghosts) and `mass_flux`.

## 4. One SIMPLE iteration

Each outer iteration inside `solve_steady()` or `advance()` runs the following sequence:

1. **Snapshot and prepare fields.** Exchange `velocity` ghosts and copy `velocity` and `mass_flux` into the previous-iterate lag buffers. Fill `pressure` boundary slots (with optional inlet extrapolation), compute `grad(p)`, and exchange `grad(p)`. On `iter == 0`, this pass runs twice when `nonorthogonal_correction` is enabled or when default inlet extrapolation is active. Fill velocity samples and compute the velocity gradient. Quadratic fits use cell data only. Cell limiters use a second boundary fill when nonorthogonal correction is active. Velocity derivatives exchange right away when reconstruction is off, or after cell limiters are computed when reconstruction is on.
2. **Assemble shared momentum system.** Build one CSR matrix and three delta-form residuals `(r_x, r_y, r_z)` in $(A + D)\,\delta\mathbf u = \mathbf b - A\mathbf u^k$:
   - Optional transient diagonal and residual (`BackwardEuler` or `Bdf2`).
   - Convection upwind Jacobian and residual (with active reconstruction/limiter and `velocity_inflow()`).
   - Inner viscous diffusion Jacobian and residual (with optional nonorthogonal correction).
   - Boundary viscous terms via `IdentityDiagonal` scratch buffer merged once via `merge_momentum_boundary_diagonal_async()`.
   - `-V_P * grad(p)_P`, optional `transpose_viscous`, and optional `body_force`.
3. **Relax and solve momentum.** Measure the global L2 residual norms, apply `apply_momentum_relaxation_async()` to form $a_P^{\mathrm{eff}} = a_P / \alpha_u$ and $d_P = V_P / a_P^{\mathrm{eff}}$, exchange `d_P`, solve each velocity component from zero (`u^* = u^k + du`), and exchange `velocity`.
4. **Compute Rhie-Chow flux.** Call `compute_rhie_chow_mass_flux_async()` to produce $m_f^*$, including relaxation lag when $\alpha_u < 1$ and transient history lag when enabled in transient mode.
5. **Assemble and check pressure correction.** Open a fresh [diagnostic batch](../diagnostics/diagnostics.md) (so `HasAnchor` reflects only the Poisson BCs), assemble the SPD matrix with `pressure_diffusivity(rho, d_p)` and `pressure_correction_boundary_view(boundary)`, and compute `base_p_rhs` via `add_continuity_source_async()`. Run `check_pressure_compatibility()` before pinning.
   - When unanchored (no `PressureOutlet` anywhere), the solver verifies two bounds separately: outer-boundary mass balance with rounding allowance `4 * max(eps<Real>, eps<Storage>) * sum(|m_boundary|)`, and RHS assembly defect (`imbalance + boundary_flux`) with allowance `1024 * max(eps<SolverReal>, eps<AccumulationReal>) * sum(|m_all|)`. Either fails via `mpi::fatal` when `compatibility.fail_on_incompatible` is true.
   - Unanchored systems are pinned symmetrically once on pass `0` with a lazily built pin mask (`select_pressure_pin()` + `build_pin_mask_from_halo()`).
6. **Solve Poisson passes and correct fluxes.** Run `poisson_passes()` solves from zero. Passes after `0` add the explicit nonorthogonal correction using the previous pass's `grad(p')` and zero the pinned RHS entry. After each solve, exchange `p'`, apply `correct_face_fluxes_async()` on the last pass using the frozen `grad(p')`, fill `p'` boundary slots, recompute `grad(p')`, and exchange `grad(p')` if another pass remains.
7. **Update fields and check continuity.** Apply `u <- u^* - d_P * grad(p')` and `p <- p + alpha_p * p'`, then compute the post-correction continuity residual and net outward boundary mass imbalance.
8. **Update the coupled equation, if present.** Exchange the corrected velocity, fill its boundary values and compute its gradient. Take one scalar increment using this gradient and the corrected mass flux. The next iteration reuses the gradient in step 1 and the updated viscosity in step 2.

Boundary profiles and providers evaluate at time `0` during `solve_steady()` and at `next_time()` during `advance()`.

## 5. Convergence, diagnostics, and output state

Both flow residuals must meet the limits below. A coupled run also checks the [turbulence residual](solver-turbulence.md#stopping-and-time-steps) in the same iteration. The loop ends at `max_iterations` even if a residual is still too large.

$$\|r_{\mathrm{mom}}\|_2 \le \max(\mathrm{abs\_tol},\; \mathrm{momentum\_tol}\cdot r_{\mathrm{mom,ref}}), \qquad
  \|r_{\mathrm{cont}}\|_2 \le \max(\mathrm{abs\_tol},\; \mathrm{continuity\_tol}\cdot r_{\mathrm{cont,ref}}).$$

Here `r_mom_ref` and `r_cont_ref` are the running maxima of `total_momentum_residual` and `continuity_residual` across iterations so far.

- **`SolveResult`:** `converged`, `iterations`, `pressure_anchored`, and `history` (one `IterationRecord` per iteration).
- **`IterationRecord`:** `iteration`, `momentum_residual[3]`, `total_momentum_residual`, `momentum_relative_residual`, `continuity_residual`, `continuity_relative_residual`, `post_correction_continuity_residual`, `boundary_mass_imbalance`, `momentum_linear_iterations[3]`, `pressure_linear_iterations` (summed across Poisson passes), `pressure_anchored`, and `pressure_compatibility_imbalance`.
- **`StepResult<Real>`:** `time`, `scheme` (actual scheme used), and `solve` (`SolveResult`).
- **Failure behavior:** hitting `max_iterations` returns `converged == false` (and `advance()` still accepts the last valid iterate). Linear nonconvergence, incompatible pure-Neumann systems (when `fail_on_incompatible` is true), and device diagnostic flags abort the MPI job.
- **Output state** includes current velocity, pressure and their gradients on owned cells, ghosts and boundary faces. The shared mass flux keeps the conservative SIMPLE correction.
- **Accessors:** `options()`, `mass_flux()`, `mass_flux_provider()` (for passing to `ConvectionOperator`), `pressure_anchored()`, `accepted_steps()`, `reset_mass_flux()`, `quadratic_degree_counts()`, and `next_time()`.

Use `solver.set_iteration_observer(callback)` to report convergence during a run. Each rank calls its own host callback with a `const si::IterationRecord&` after each completed iteration, including the last. The residuals are already global. Register only on rank zero for local printing and pass `{}` to remove the callback.

The solver owns one `diagnostics::Status` combining `transport::scalar::DiagnosticGroup`, `transport::balance::DiagnosticGroup`, `transport::transient::DiagnosticGroup`, and `transport::incompressible::DiagnosticGroup`.

## 6. Thermal coupling

`ThermalCoupling<Exec, Real, Storage, Layout>` (`thermal.hpp`) couples a constant-$c_p$ temperature equation (`T`) to `SimpleSolver` without duplicating scalar discretization code. It wraps [`solvers::scalar::Solver`](solver-scalar.md), scales the shared `mass_flux` view by $c_p$ via `ScaledFaceMassFlux` (so convection uses enthalpy units $\rho c_p u T$ and `boundary::scalar::FixedFlux` takes heat-flux density directly), and stores cell heat capacity $\rho c_p V_P$ for transient runs.

- **`ThermalOptions`:** `heat_capacity = 1.0` (must be finite and positive) and `scalar` (`solvers::scalar::Options`, defaulting to `Steady`, `field_tag = 101`, `gradient_tag = 102`).
- `scalar.convection_quadrature` must be `Centroid`.
- Allocate temperature and its three-component gradient independently on `CellExtnd`. Complete the flow correction before calling the energy solver. The energy solver reads the face field directly and leaves it unchanged.
- The thermal MPI tags must be nonnegative, distinct, and must not collide with any of the 8 flow solver tags.

```cpp
// Both the energy equation and SIMPLE borrow the same face field.
si::ThermalOptions thermal_options;
thermal_options.heat_capacity = 1005.0;

si::ThermalCoupling<Exec, Real> thermal(
    host, mesh, connectivity, geometry, halo_plan,
    temperature.view(), grad_t.view(), mass_flux.view(), thermal_options, options, comm, exec);

const tp::UniformCoefficient<Real> k{Real{0.025}};
// thermal_boundary is a finalized physical manager with temperature data.
const auto temp_boundary = inc::temperature_boundary_view(thermal_boundary);
const auto res = thermal.solve_steady(temp_boundary, k);
```

- The projection borrows the physical manager. Keep it alive for each solve. Inlets and isothermal walls supply fixed temperatures, heat-flux walls supply outward heat flux, and adiabatic walls, symmetry and slip walls have zero normal gradient. A pressure outlet has zero diffusive gradient in either direction. Only incoming mass samples its prescribed backflow temperature. Rejected or missing backflow data trigger the convection diagnostics.
- A finalized [scalar boundary manager](../boundary/boundary-scalar.md) also works as `temp_boundary`. Pass a conductivity provider $\lambda \ge 0$ (wrapped internally in `IsotropicDiffusion`), and an optional volumetric heat-source density provider ($q'''$, defaulting to zero).
- For transient runs, set `thermal_options.scalar.time_scheme` and `time_step`, call `thermal.initialize_history(initial_time)` once, and call `thermal.advance(temp_boundary, k, source)` after each flow step.
- Use `scalar_solver()` for direct access to the wrapped `solvers::scalar::Solver`, and `heat_capacity()` to read $c_p$.

## 7. Command-line application

`krona_incompressible_solver` runs steady or transient SIMPLE with constant density, uniform molecular viscosity and a uniform volumetric force. Enable [SA-neg](solver-turbulence.md#run-from-toml) to add a spatially varying eddy viscosity. An optional energy equation uses the corrected face mass flow rates. See [flow configuration](../transport/transport-incompressible.md) for the `[flow]` schema.

```sh
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml --outdir results -v
```

Use the same MPI size as the mesh partition. The application reads physical patches from `bc.toml`, including tabulated profiles. It uses the default pressure projection. For a hydrostatic field requiring a prescribed wall pressure gradient, supply a separate `pressure_boundary` through the C++ interface in section 3.

- `-v` reports the mesh, physical steps, stopping decisions and residual norms. `-vv` also reports each SIMPLE iteration and the Krylov counts for the three velocity components and pressure correction. Reaching the SIMPLE limit keeps the last valid state and returns success.
- `--outdir` overrides `[flow.output].directory`. Without either setting, no snapshots are written. Steady solves and transient runs with `every = 0` write `incompressible.h5`. For `every > 0`, transient runs write `step_N.h5` at multiples of the interval and at the final step.
- A [snapshot](../io/solver-fields.md#application-snapshots) contains pressure, velocity and, for thermal runs, temperature on owned cells and boundary faces. The same groups can include their gradients. `[flow.initial].snapshot` replaces all uniform initial fields. A thermal restart requires a positive temperature field in the snapshot. Use the same decomposition. A steady snapshot starts physical time and step numbering at zero. A transient snapshot continues both, and `steps` counts additional steps.
- Restart reconstructs mass fluxes from velocity and begins with one history level. BDF2 therefore uses backward Euler on the first step after restart. The reconstructed flux and missing older level can change the trajectory compared with an uninterrupted run.

### Turbulent runs

Use `[flow.turbulence]` for the [SA-neg equation](solver-turbulence.md#run-from-toml).
The application computes wall distances once from the physical no-slip patches.
With `-vv`, each SIMPLE iteration also reports the SA residual and linear iteration count.
A restart reads the signed working variable from the flow snapshot.
See [snapshot fields](../io/solver-fields.md#application-snapshots) for the wall and viscosity data.

### Thermal runs

Add `[flow.thermal]` to enable the temperature equation.

```toml
[flow.initial]
pressure = 0.0
velocity = [0.0, 0.0, 0.0]
temperature = 300.0

[flow.thermal]
heat_capacity = 1000.0
conductivity = 0.5
source = 0.0
```

The application uses `si::make_thermal_options(config)`, a thermal constant-density material and the same physical boundary manager for momentum and energy. Give each velocity inlet a positive absolute temperature. For a pressure outlet with `DIRECTION_TEMPERATURE`, supply a positive backflow temperature. Use `ISOTHERMAL_WALL` for fixed temperature or `HEAT_FLUX_WALL` for specified outward heat flux in W/m². Positive flux removes heat from the fluid.

For steady flow, the energy solve follows the completed SIMPLE loop. For transient flow, both histories start at the same time and advance once per physical step. A step at the SIMPLE iteration limit still advances temperature using the last corrected mass flux. The coupling is one-way. Fluid properties and momentum are independent of temperature. The model omits buoyancy, viscous heating and conduction in solid regions.

Use `-v` for global temperature extrema and `-vv` for linear iterations per temperature update. Each update solves a frozen scalar system. If deferred terms are active, choose enough updates to resolve them. Temperature does not enter the SIMPLE stopping test. With SA-neg enabled, temperature uses the same corrected mass flux and the specified molecular conductivity. There is no turbulent heat flux in this temperature solve. For steady conduction in a closed domain, provide a temperature reference such as an isothermal wall. Prescribing heat flux alone leaves the absolute temperature undetermined.
