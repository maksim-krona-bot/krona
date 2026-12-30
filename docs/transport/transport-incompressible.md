# Incompressible transport

`krona::transport::incompressible` provides the finite-volume building blocks for segregated incompressible solvers (such as SIMPLE): boundary adapters, Rhie-Chow face mass fluxes, pressure-correction coupling, pure-Neumann compatibility and pinning, momentum relaxation helpers, body forces, and the explicit transpose viscous term.

The operators are header-only and do not depend on Trilinos. Link `krona::transport_incompressible` for the operators and `krona::transport_incompressible_config` for the optional TOML reader. For shared boundary managers and projected views, see [patch managers and projections](../boundary/boundary.md).

## Contents

- [1. Signs, storage, and headers](#1-signs-storage-and-headers)
- [2. Boundary adapters and field filling](#2-boundary-adapters-and-field-filling)
- [3. Face mass flux and Rhie-Chow](#3-face-mass-flux-and-rhie-chow)
- [4. Pressure correction, compatibility, and pinning](#4-pressure-correction-compatibility-and-pinning)
- [5. Momentum helpers](#5-momentum-helpers)
- [6. Typical SIMPLE iteration order](#6-typical-simple-iteration-order)
- [7. Diagnostics and completion](#7-diagnostics-and-completion)
- [8. Flow configuration](#8-flow-configuration)

## 1. Signs, storage, and headers

All quantities use the integrated finite-volume form (no division by cell volume):

- **Mass flow rate** $m_f = \rho_f A_f (\mathbf u_f \cdot \mathbf n_f)$ is integrated over the face area and positive along the stored owner-outward unit normal (owner to neighbour on inner faces, outward on boundary faces).
- **Residuals and RHS vectors** follow $r = b - A\phi$. Outward fluxes are subtracted from owned rows.
- **Momentum mobility** $d_P = V_P / a_P^{\mathrm{eff}}$ is the owned cell volume divided by the relaxed momentum matrix diagonal.

| Range | Used for |
| --- | --- |
| `n_own` | Owned RHS/residual views, `volumes`, `diagonal` map, `bc_diag` scratch buffer, and outputs of `apply_*_correction_async()` and `add_momentum_body_force_async()`. |
| `n_cells` | Owned cells plus MPI ghosts: cell velocity, `p`, `p'`, `grad(p)`, `d_P`, and the pin mask. |
| `n_faces` | Face mass fluxes (`[0, n_inner_faces)` inner and MPI interface, `[n_inner_faces, n_faces)` boundary). |
| `required_field_size()` | Extended fields with boundary-face slots passed to `fill_pressure_boundary_async()`, `fill_velocity_boundary_async()`, and `extrapolate_inlet_pressure_async()`. |

Two umbrella headers group related helpers:

- `<krona/transport/incompressible/boundary_adapters.hpp>`: `convection_inflow.hpp`, `momentum_boundary.hpp`, `pressure_boundary.hpp`.
- `<krona/transport/incompressible/continuity.hpp>`: `boundary/fill_pressure.hpp`, `continuity_source.hpp`, `flux_correction.hpp`, `pressure_compatibility.hpp`, `pressure_correction.hpp`, `pressure_diffusivity.hpp`.

Include `boundary/velocity_boundary.hpp`, `interpolated_mass_flux.hpp`, `momentum_source.hpp`, `pressure_pin.hpp`, `pressure_source.hpp`, `relaxation.hpp`, `rhie_chow.hpp`, `rhie_chow_face.hpp`, `status.hpp`, and `transpose_viscous.hpp` directly as needed.

Functions accept strided rank-1 Kokkos views (storage precision may differ from arithmetic `Real`). Keep inputs disjoint from written outputs unless noted otherwise. Most functions assume a mesh with `faces_grouped == true`, `FaceCells`, `CellGeometry`, and `FaceGeometry` attached; functions that gather incident faces also need complete owned `CellFaces`.

## 2. Boundary adapters and field filling

All built-in incompressible physical conditions behave as follows (compressible-only conditions fail with `BadBoundary` or abort during projection):

| Physical condition | Pressure `p` | Correction `p'` | Velocity face slot | Boundary mass flux | Momentum boundary | Convection inflow |
| --- | --- | --- | --- | --- | --- | --- |
| `AdiabaticWall`, `IsothermalWall`, `HeatFluxWall` | `NormalGradient{0}` | `NormalGradient{0}` | Prescribed `velocity` | $\rho_f A_f (\mathbf u_w \cdot \mathbf n)$ | No-slip affine relation | Prescribed `velocity` (`IsothermalWall` also gives `temperature`) |
| `VelocityInlet` | `NormalGradient{0}` (or linear extrapolation) | `NormalGradient{0}` | Prescribed `velocity` | $\rho_f A_f (\mathbf u_{\mathrm{in}} \cdot \mathbf n)$ | No-slip affine relation | Prescribed `velocity` and `temperature` |
| `SlipWall`, `Symmetry` | `NormalGradient{0}` | `NormalGradient{0}` | `slip_relation` (zero normal slip) | $\rho_f A_f (\mathbf u_w \cdot \mathbf n)$ (`0` for `Symmetry`) | Isotropic diagonal + deferred RHS | Rejected (`NaN` -> `BadInflow`) |
| `PressureOutlet` (outflow, $u_n \ge 0$) | `FixedValue{p_out}` (profiled ok) | `FixedValue{0}` | $\mathbf u_O + \delta$ | Rhie-Chow (or $\rho_f A_f u_n$ in interpolated helper) | Zero normal gradient (no-op) | Not sampled |
| `PressureOutlet` (backflow, $u_n < 0$) | `FixedValue{p_out}` (profiled ok) | `FixedValue{0}` | Backflow policy | Backflow policy | No-slip with backflow velocity | Backflow velocity (`DirectionTemperature` for `T`) |

See [physical boundary conditions](../boundary/boundary-physical.md) and [scalar boundary conditions](../boundary/boundary-scalar.md) for patch setup, profiles, and `BackflowMode`.

### Pressure projection views

`PressureProjectionView<Manager, Field>` (`boundary/pressure_boundary.hpp`) derives from [`boundary::ProjectedView`](../boundary/boundary.md) and maps a finalized `boundary::physical::Manager` to scalar pressure conditions without copying patches or storing per-face data.

- `pressure_boundary_view(manager)` (`PressureField::Pressure`) maps `PressureOutlet` to `FixedValue{p_out}` (preserving spatial or temporal profiles) and all other built-in incompressible conditions to `NormalGradient{0}`.
- `pressure_correction_boundary_view(manager)` (`PressureField::Correction`) maps `PressureOutlet` to `FixedValue{0}` and all other built-in incompressible conditions to `NormalGradient{0}`.
- Both helpers delete rvalue overloads. Keep `manager` alive at a fixed address for as long as a view exists.
- The view reads `manager`'s current finalization state, validates mapped providers against each patch range, and exposes `real_type` (matching `boundary::PatchManager` and `boundary::ProjectedView`).

### Filling extended face slots

```cpp
#include <krona/transport/incompressible/boundary/fill_pressure.hpp>
#include <krona/transport/incompressible/boundary/pressure_boundary.hpp>
#include <krona/transport/incompressible/boundary/velocity_boundary.hpp>

namespace inc = krona::transport::incompressible;
namespace gr = krona::numerics::gradient;

const auto p_bc = inc::pressure_boundary_view(boundary);
const auto grad_p = gr::cell_gradients(grad_p_field.view());
const auto p_corr = gr::GradientCorrection{grad_p};

status.begin_async();
inc::fill_pressure_boundary_async(p_bc, p.component(0), status, p_corr, time);
inc::extrapolate_inlet_pressure_async(boundary, p.component(0), grad_p, status, time);
inc::fill_velocity_boundary_async(boundary, u.component(0), u.component(1), u.component(2), status, vel_corr, time);
(void)status.check();
```

- `fill_pressure_boundary_async(pressure_view, field, status, correction = {}, time = 0, law = {})` (`boundary/fill_pressure.hpp`) forwards to `boundary::scalar::fill_component_async()`, recording invalid relations as `BadBoundary` and invalid owner/output values as `BadSystem`. Note that `time` comes before `law`. Pass `law` only when using a `boundary::scalar::Manager` with `FixedFlux`.
- `extrapolate_inlet_pressure_async(boundary, pressure, grad_p, status, time = 0)` (`boundary/pressure_boundary.hpp`) overwrites `VelocityInlet` face slots (plain or profiled) with $p_O + \nabla p_O \cdot (\mathbf x_f - \mathbf x_O)$. Call it after `fill_pressure_boundary_async()`.
- `fill_velocity_boundary_async(boundary, u_x, u_y, u_z, status, correction = {}, time = 0)` (`boundary/velocity_boundary.hpp`) dispatches through `boundary::for_each_face_async()` and works for both thermal and nonthermal physical managers (no heat-flux law needed; pressure slots are untouched). Nonfinite `correction(c)` flags `BadSystem` here, while momentum boundary and Rhie-Chow flag `BadCorrection`.

### Convection inflow policies

`boundary/convection_inflow.hpp` adapts `boundary::physical::Manager` for [`ConvectionOperator`](scalar/transport-scalar-convection.md):

- `velocity_inflow(component, density)` returns `VelocityInflow<Density>` for component `0`, `1`, or `2`. On `PressureOutlet` backflow, it computes $u_n = m_f / (\rho_f A_f)$ using the operator's sample area/weight, so it works for both centroid and multi-point quadrature.
- `TemperatureInflow{}` supplies fluid temperature on `VelocityInlet`, `IsothermalWall`, and `PressureOutlet` when `backflow.mode == BackflowMode::DirectionTemperature` and both `pressure` (finite) and `backflow.temperature` (finite, positive) are valid.
- Unsupported, rejected, or invalid inflow faces return quiet `NaN` so scalar convection flags `BadInflow`.

For a projected temperature field, use `temperature_boundary_view(manager)`. Its pressure outlets use the [scalar outlet rule](scalar/transport-scalar-convection.md#6-inflow-and-boundary-profiles). Only inward convection reads the backflow temperature. Diffusion keeps a zero normal gradient. `TemperatureBoundaryInflow` names the default scalar inflow policy.

### Momentum boundary assembly

`add_momentum_boundary_async(target, boundary, status, viscosity, prev_velocity, normal_speed, correction = {}, time = 0)` (`boundary/momentum_boundary.hpp`) adds boundary viscous terms to one shared matrix diagonal and three component RHS views.

- `target` is a `MomentumSystemView{values, rhs_x, rhs_y, rhs_z, entries}` (or duck-typed equivalent) where `entries.diagonal(cell)` maps owned cells into `values`.
- No-slip walls, `VelocityInlet`, and allowed `PressureOutlet` backflow reuse `boundary::physical::no_slip_relation`.
- `SlipWall` and `Symmetry` add the isotropic diagonal $\mu A_f / d$ and move the normal-projection part into the RHS as $\mathbf u_{\mathrm{prev}} (\mu A_f / d) + \mu A_f\,\mathrm{rel.normal\_gradient}(\mathbf u_{\mathrm{prev}})$ so all three velocity components share one matrix.
- `PressureOutlet` outflow ($u_n \ge 0$) is a no-op (zero normal velocity gradient). Use `flux_normal_speed(flux, density)` (centroid faces only: $m_f / (\rho_f A_f)$) or `cell_normal_speed(velocity)` ($\mathbf u_O \cdot \mathbf n$) to supply `normal_speed`.
- Matrix updates and RHS updates use atomics. Nonzero diagonals must stay strictly positive after conversion to the matrix value type.

## 3. Face mass flux and Rhie-Chow

### Initial interpolated flux

`compute_interpolated_mass_flux_async<Real>(mesh, aux_geometry, boundary, mass_flux, u_x, u_y, u_z, density, status, time)` (`interpolated_mass_flux.hpp`) fills `mass_flux` from linearly interpolated cell velocities on inner faces and physical conditions on boundary faces (using $\mathbf u_O \cdot \mathbf n$ on `PressureOutlet` outflow). `Real` must match the boundary manager's `real_type`, and `time` is required. `density` can be a positive scalar constant or a face provider callable on both interior and boundary contexts. Use it to initialize `mass_flux` and transient history before the first Rhie-Chow call.

### Rhie-Chow predictor flux

```cpp
#include <krona/transport/incompressible/rhie_chow.hpp>

using AllStatus = krona::diagnostics::Status<Exec, krona::transport::scalar::DiagnosticGroup,
                                             krona::transport::incompressible::DiagnosticGroup>;
AllStatus rc_status(exec);
rc_status.begin_async();
inc::compute_rhie_chow_mass_flux_async<Real>(
    mesh, aux_geometry, boundary, mass_flux_star,
    u_x, u_y, u_z, pressure, grad_p, d_p,
    density, rc_status, time,
    inc::relaxation_lag(alpha_u, mass_flux_prev, u_x_prev, u_y_prev, u_z_prev));
(void)rc_status.check();
```

The signature takes trailing defaults `time = 0`, `relaxation = NoRelaxationLag{}`, `transient = NoTransientLag{}`, and `velocity_correction = boundary::physical::ZeroVelocityIncrement{}`. Pass `{}` for `aux_geometry` to compute metrics on demand, or pass the same cached metrics used by the pressure-correction Poisson solve. All cell inputs (`u_x/y/z`, `pressure`, `grad_p`, `d_p`) must cover `n_cells` with current MPI ghosts.

- **Inner and MPI-interface faces:** reuses `rhie_chow_face()` and [`scalar::diffusion::interior_flux()`](scalar/transport-scalar-diffusion.md#6-nonorthogonal-correction) with arithmetic interpolation of `d_P` ($\bar d_f$):

  $$m_f^* = \rho_f \left[ A_f\,\bar{\mathbf u}_f \cdot \mathbf n_f + \bar d_f \left( \frac{A_f}{h_f}(p_O - p_N) - \mathbf T_f \cdot \overline{\nabla p}_f + A_f\,\overline{\nabla p}_f \cdot \mathbf n_f \right) \right].$$

  Any linear pressure field cancels identically on both orthogonal and nonorthogonal meshes.
- **Boundary faces:** Neumann patches write their prescribed mass flux (`0` for `Symmetry`). `PressureOutlet` computes $u_n = (\mathbf u_O + \delta) \cdot \mathbf n$; if $u_n < 0$, it applies the backflow policy (or flags `BadBackflow`). On outflow, it shifts pressure by $p_O$ for gauge-invariant roundoff, zeroes noise within $64\varepsilon \cdot \text{scale}$, and checks the backflow policy if the pressure term reverses the flux.
- **Relaxation lag** (`relaxation_lag(alpha_u, mass_flux_prev, u_x_prev, u_y_prev, u_z_prev)`): adds $(1 - \alpha_u)(m_f^{\mathrm{prev}} - \rho_f A_f \bar{\mathbf u}_f^{\mathrm{prev}} \cdot \mathbf n_f)$ on inner faces so the converged steady solution does not depend on $\alpha_u$. Skipped when `alpha_u == 1` or under `NoRelaxationLag{}`.
- **Transient lag** (`transient_lag(derivative, levels)`): pairs a [`numerics::time::Derivative`](../numerics/numerics-time.md) (`BackwardEuler` or `Bdf2`) with a `Kokkos::Array` of `TransientLevel{mass_flux, u_x, u_y, u_z, density}` ordered newest first (`levels[0]` matches `weights[1]`). Adds $\rho_f \bar d_f \sum_{j \ge 1} (-w_j)(m_f^j - \rho_f^j A_f \bar{\mathbf u}_f^j \cdot \mathbf n_f)$ on inner faces.
- **Per-face helper** (`rhie_chow_face.hpp`): `rhie_chow_face(metrics, density, mobility, gradient, flags)` returns a `RhieChowFace<Real>` for custom inner-face kernels (such as coupled assemblers) with `mass_flux(velocity, p_o, p_n)`, `pressure_coefficient()`, `owner_velocity_coefficient()`, and `neighbour_velocity_coefficient()`. Discard the result if `pressure.conductance == 0`.

> [!NOTE]
> `compute_rhie_chow_mass_flux_async()` requires **both** `transport::scalar::DiagnosticGroup` and `transport::incompressible::DiagnosticGroup` in `status`. Because calling `boundary_flux()` on a `PressureOutlet` sets `scalar::detail::HasAnchor`, open a **fresh** status batch before assembling the pressure-correction Poisson system.

## 4. Pressure correction, compatibility, and pinning

### Diffusivity and continuity RHS

- `pressure_diffusivity(density, d_p)` (`pressure_diffusivity.hpp`) returns `PressureDiffusivity`, which evaluates $\rho_f \bar d_f$ using arithmetic interpolation of `d_P` (owned + ghosts) and sets `needs_geometric_weight = true`. Share this exact provider and `aux_geometry` between the Poisson [`DiffusionOperator`](scalar/transport-scalar-diffusion.md) and `correct_face_fluxes_async()` so discrete continuity holds after flux correction.
- `add_continuity_source_async<Real>(mesh, connectivity, rhs, mass_flux, status, mass_time_derivative = NoMassTimeDerivative{})` (`continuity_source.hpp`) forwards to [`transport::balance::add_flux_residual_async()`](transport-balance.md#4-source-and-face-jacobians) with `DiagnosticGroup`. It adds $-\sum m_f^*$ (and $-V_P\,\mathrm d\rho/\mathrm dt$ when a cell provider is supplied; pass `CellGeometry` in that case) using atomic-free cell gather.

### Global compatibility check

For pure-Neumann pressure systems (no `PressureOutlet` patch anywhere in the communicator), the RHS must sum to zero globally before you pin a cell — zeroing `rhs(k)` hides any imbalance. Call `check_pressure_compatibility()` (`pressure_compatibility.hpp`) **collectively on every rank, before pinning**:

```cpp
const bool local_anchor = transport::scalar::has_local_diffusion_anchor(poisson_report);
const auto compat = inc::check_pressure_compatibility(
    comm, exec, mesh, base_p_rhs, mass_flux_star, local_anchor, options);
```

- A shorter overload `(comm, exec, rhs, local_anchor, options = {})` checks only `sum(rhs)` against `sum(|rhs|)`. Passing `mesh` and `mass_flux` also computes `report.boundary_flux` and scales against `max(sum(|rhs|), sum(|m_boundary|))`.
- `CompatibilityOptions` controls `relative_tolerance` (default `max(1e-10, 1024 * eps(AccumulationReal))`), `absolute_tolerance` (default `0`), and `fail_on_incompatible` (default `true`). Widen `relative_tolerance` if `rhs` or `mass_flux` uses narrower storage than `AccumulationReal` (for example in `MIXED`).
- `CompatibilityReport` returns `anchored`, `compatible`, `imbalance`, `scale`, and `boundary_flux`.
- Both compatibility checks and pinning assume a single connected mesh domain.

### Symmetric pinning

`pressure_pin.hpp` breaks a pure-Neumann nullspace on device without downloading matrix entries:

1. `has_global_diffusion_anchor(comm, local_anchor)` runs a blocking `MPI_LOR` reduction.
2. `select_pressure_pin(comm, n_own)` runs a blocking `MPI_MIN` reduction and selects the lowest rank with `n_own > 0` and its local cell `0`, returning `PressurePinSelection` (`owner_rank`, `local_cell`, `global_cell`, `has_pin()`, `is_owner(rank)`).
3. Build a device mask of length `n_cells` once per mesh topology:
   - `build_pin_mask_from_halo(mesh, halo_plan, comm, tag, exec, selection)` marks the pinned owned or ghost cell with one halo exchange (needs `MeshData::Halo` and a reserved MPI tag).
   - `build_pin_mask_from_gids(comm, n_own, cell_gids, exec, selection)` broadcasts the global cell ID via `MPI_Bcast` (no halo tag needed; writes `selection.global_cell`).
4. `pin_pressure_system_async(mesh, system, is_pinned, status)` zeroes all off-diagonal entries touching the pinned cell (including remote columns on neighbour ranks, with atomic stores for multi-face pairs), sets `rhs(k) = 0`, and keeps the existing positive diagonal `A(k, k)` to preserve scaling and SPD structure for CG + AMG. On an isolated single-cell closed mesh (`n_own == n_cells == 1, n_inner_faces == 0`) with zero diagonal, it sets `A(0, 0) = 1`.

`system` is any duck-typed view exposing writable `values`, writable `rhs`, and `entries` (`owner_entries`, `neighbour_entries`, `diagonal`) — no Trilinos dependency. See [matrix and vector assembly](transport-assembly.md) for matching `entry_map` layouts.

### Flux and field corrections

After solving for $p'^{(k+1)}$ and halo-exchanging $p'^{(k+1)}$, call `correct_face_fluxes_async()` **before** overwriting the frozen $\nabla p'^{(k)}$ used in the last Poisson RHS assembly:

```cpp
// p_prime ghosts are current; correction still holds the frozen grad(p')^(k).
flux_status.begin_async();
inc::correct_face_fluxes_async<Real>(
    mesh, aux_geometry, p_corr_bc, mass_flux_star, mass_flux, p_prime,
    p_diffusivity, flux_status, p_prime_correction, time);
(void)flux_status.check();
```

- `correct_face_fluxes_async()` (`flux_correction.hpp`) adds $a_f(p'_O - p'_N) + c_f^{(k)}$ on inner faces and $a_b p'_O + c_b^{(k)}$ on boundary faces (zero on `NormalGradient{0}` patches). In-place aliasing (`mass_flux_out == mass_flux_star`) is supported. `Real` must match `pressure_view`'s `real_type`. Like Rhie-Chow, it needs both `scalar::DiagnosticGroup` and `incompressible::DiagnosticGroup`, and sets `HasAnchor` on Dirichlet outlets — open a fresh batch before the next Poisson assembly.
- After filling boundary slots of $p'^{(k+1)}$ (if your gradient scheme uses them) and recomputing $\nabla p'^{(k+1)}$ (`pressure_correction.hpp`):
  - `apply_velocity_correction_async<Real>(n_own, u_x, u_y, u_z, d_p, grad_p_prime, status)` updates $\mathbf u_P \leftarrow \mathbf u_P^* - d_P \nabla p'_P$ on `[0, n_own)`.
  - `apply_pressure_correction_async<Real>(n_own, pressure, p_prime, alpha_p, status)` updates $p_P \leftarrow p_P + \alpha_p p'_P$ on `[0, n_own)` for finite $\alpha_p \in (0, 1]$.
  - Ghost cells are left untouched; halo-exchange updated `u` and `p` afterwards.

## 5. Momentum helpers

### Pressure gradient and body forces

- `add_pressure_source_async(source_op, rhs_x, rhs_y, rhs_z, grad_p, status)` (`pressure_source.hpp`) adds $-V_P \nabla p_P$ to all three momentum RHS/residual views through `transport::balance::SourceOperator` (registers `transport::balance::DiagnosticGroup`). For one component (`0`, `1`, or `2`), use `pressure_gradient_source<Real>(component, grad_p)`.
- `add_momentum_body_force_async<Real>(mesh, r_x, r_y, r_z, body_force, status)` (`momentum_source.hpp`) evaluates a 3-component volumetric force provider once per owned cell, multiplies by $V_P$, and adds to `(r_x, r_y, r_z)` under `DiagnosticGroup`. Note that `Real` has no default template argument here.

### Explicit transpose viscous term

`add_transpose_viscous_async<Real, Policy>(mesh, connectivity, aux_geometry, boundary, rhs_x, rhs_y, rhs_z, grad_u, grad_v, grad_w, viscosity, status, bulk_viscosity = UniformCoefficient<Real>{0}, time = 0, policy = {})` (`transpose_viscous.hpp`) adds the explicit remainder of the Newtonian stress tensor (see [viscous constitutive laws](../numerics/numerics-viscous.md)):

$$A_f \left(\tau - \mu \nabla \mathbf u\right) \mathbf n_f, \qquad \tau - \mu \nabla \mathbf u = \mu (\nabla \mathbf u)^T + \left(\zeta - \tfrac{2}{3}\mu\right)(\nabla \cdot \mathbf u)\mathbf I.$$

- Pass `NoTransposeViscous{}` as `Policy` to skip all validation and kernels at compile time (default is `TransposeViscous`).
- Inner faces use atomic-free cell gather in owner-to-neighbour order (`+force` on owner, `-force` on neighbour).
- On `SlipWall` and `Symmetry`, only the normal traction component is kept so tangential shear stays zero.
- Gradients (`grad_u`, `grad_v`, `grad_w`) must cover `n_cells` with current ghosts. `bulk_viscosity` defaults to uniform zero (Stokes' hypothesis).

### Shared boundary diagonal and Patankar relaxation

When all three velocity components share one matrix in delta form $(A + D)\,\delta\mathbf u = \mathbf b - A\mathbf u_k$, use `relaxation.hpp`:

1. Pass `IdentityDiagonal<Space>{owned}` as `entries.diagonal` (with a zeroed `n_own` scratch view `bc_diag` as `values`) to `add_momentum_boundary_async()`. This collects the boundary diagonal without allocating an index map.
2. Call `merge_momentum_boundary_diagonal_async<Real>(matrix, bc_diag, u_x, u_y, u_z, r_x, r_y, r_z, status)`. It adds `bc_diag(i)` to the shared diagonal once and subtracts `bc_diag(i) * u_k_c(i)` from each residual `r_c(i)` so the diagonal is not tripled.
3. Call `apply_momentum_relaxation_async<Real>(matrix, volumes, d_out, alpha_u, status)` with $\alpha_u \in (0, 1]$. It updates the diagonal in place to $a_P^{\mathrm{eff}} = a_P / \alpha_u$ and writes $d_P = V_P / a_P^{\mathrm{eff}}$ into `d_out[0..n_own)`. No RHS shift is added because $D\mathbf u_k$ cancels in delta form.
4. Halo-exchange `d_out` before calling `compute_rhie_chow_mass_flux_async()`.

## 6. Typical SIMPLE iteration order

1. Fill boundary slots of `p` (plus optional `extrapolate_inlet_pressure_async()`), halo-exchange `p`, and compute `grad(p)`.
2. Assemble the shared momentum matrix and three delta-form residuals (using `IdentityDiagonal` + `merge_momentum_boundary_diagonal_async()`, `add_pressure_source_async()`, and optional `add_momentum_body_force_async()` / `add_transpose_viscous_async()`).
3. Call `apply_momentum_relaxation_async()` to form $a_P^{\mathrm{eff}}$ and $d_P$, then halo-exchange `d_P`.
4. Solve the three momentum delta equations, update $\mathbf u^*$, and halo-exchange $\mathbf u^*$.
5. Run `compute_rhie_chow_mass_flux_async()` (with `scalar` + `incompressible` diagnostic groups) to produce $m_f^*$.
6. Open a **fresh** status batch. Assemble the pressure-correction Poisson matrix using `pressure_diffusivity()` and `pressure_correction_boundary_view()`, and call `add_continuity_source_async()`.
7. Pass `has_local_diffusion_anchor(poisson_report)` to `check_pressure_compatibility()` **before** pinning. If unanchored, call `pin_pressure_system_async()`.
8. Solve for $p'^{(k+1)}$. For nonorthogonal meshes, run correction passes against the same matrix and keep the frozen $\nabla p'^{(k)}$ from the last RHS pass.
9. Halo-exchange $p'^{(k+1)}$, then call `correct_face_fluxes_async()` using the frozen $\nabla p'^{(k)}$.
10. Fill boundary slots of $p'^{(k+1)}$ if your gradient operator needs them, recompute $\nabla p'^{(k+1)}$, call `apply_velocity_correction_async()` and `apply_pressure_correction_async()`, and halo-exchange `u` and `p`.

## 7. Diagnostics and completion

`AssemblyStatus<Exec>` (`status.hpp`) aliases `diagnostics::Status<Exec, DiagnosticGroup>`. See [diagnostics](../diagnostics/diagnostics.md) for custom combined status batches.

| `detail::AssemblyFlag` | Meaning |
| --- | --- |
| `BadViscosity` | Dynamic (or bulk) viscosity is nonfinite or negative. |
| `BadBoundary` | Unsupported condition, invalid boundary geometry/parameters, or failed boundary evaluation. |
| `BadCorrection` | Nonfinite explicit tangential velocity correction (in `add_momentum_boundary_async()` and Rhie-Chow). |
| `BadBackflow` | Reverse flow at a `PressureOutlet` under `BackflowMode::Reject` or with invalid backflow parameters. |
| `BadSystem` | Nonfinite or invalid inputs, nonrepresentable diagonals/stores, or overflowing matrix/RHS updates (also nonfinite correction in `fill_velocity_boundary_async()`). |

Required diagnostic groups when building a custom `diagnostics::Status<Exec, ...>`:

| Functions | Required groups |
| --- | --- |
| `compute_rhie_chow_mass_flux_async()`, `correct_face_fluxes_async()` | `transport::scalar::DiagnosticGroup` + `transport::incompressible::DiagnosticGroup` |
| `add_pressure_source_async()` | `transport::balance::DiagnosticGroup` |
| All other `*_async()` functions in this module | `transport::incompressible::DiagnosticGroup` |

Completion rules:

| Operation | Behavior |
| --- | --- |
| `*_async()` functions | Validate host inputs and queue kernels on `status.execution_space_instance()`; no fence, halo exchange, or commit. |
| `status.check()` | Copies flags, fences the execution instance, and aborts via `mpi::require` on error. Failed batches are not rolled back. |
| `check_pressure_compatibility()`, `has_global_diffusion_anchor()`, `select_pressure_pin()`, `build_pin_mask_*()` | Blocking MPI collectives. Call on every rank in `comm`. |

## 8. Flow configuration

Include `<krona/transport/incompressible/config.hpp>` to read the `[flow]` table.
The reader works with `KRONA_LINALG_BACKEND=NONE`.

```cpp
namespace inc = krona::transport::incompressible;
const inc::Configuration config = inc::read_config("flow.toml", comm);
```

Call `read_config` on every rank. Rank zero reads the file and broadcasts its text. Use `parse_config(text)` for a local TOML string. The returned configuration owns its values. Pass `config.solver` directly to [SIMPLE](../solvers/solver-incompressible.md#2-options-and-mpi-tags). When enabled, `config.thermal->solver` and `config.turbulence->solver` each own scalar controls. They inherit the flow time scheme, step size, gradient settings and diffusion geometry during parsing. Each equation keeps its own reconstruction, linear solver, relaxation and MPI tags.

| Section under `flow` | Purpose |
| --- | --- |
| `physics`, `transport` | Constant density, force per unit volume, dynamic and bulk viscosity, and transpose viscous terms. |
| `initial` | Uniform gauge pressure, velocity, optional temperature and signed `nu_tilde`, or a field snapshot. Omit all uniform values when using `snapshot`. |
| `numerics` | Convection, reconstruction, gradients and diffusion. Momentum uses centroid quadrature. Enabling nonorthogonal correction disables the orthogonality requirement by default. |
| `time` | Choose `steady`, `backward_euler` or `bdf2`. Only transient runs accept `dt` and `steps`. |
| `simple`, `compatibility` | Iteration limit, relaxation, residual tolerances and pure-Neumann mass balance. |
| `linear_solver.momentum`, `linear_solver.pressure`, `linear_solver.temperature`, `linear_solver.nu_tilde` | Independent Krylov controls and optional `trilinos` overrides. An omitted relative tolerance keeps the precision-dependent backend default. |
| `turbulence`, `turbulence.reconstruction` | Optional [SA-neg equation](../solvers/solver-turbulence.md#run-from-toml) with its own advection, relaxation, stopping criteria and halo tags. |
| `thermal` | Optional constant-property temperature equation. Requires positive `heat_capacity` in J/(kg K) and `conductivity` in W/(m K). The uniform `source` in W/m³ defaults to zero. |
| `thermal.reconstruction` | Independent temperature convection controls using the same methods as momentum. Defaults to first order. |
| `mpi` | Eight nonnegative, distinct halo tags. |
| `output` | Snapshot directory and interval. An interval of zero selects the final field only. |

Omit `[flow.thermal]` for isothermal flow. With this table present, the initial temperature defaults to 300 K for a uniform start. A restart reads temperature from the same snapshot as pressure and velocity. The thermal equation shares the flow time scheme, step size, gradient and diffusion geometry. Disabling momentum convection still permits energy advection by the corrected mass flux.

Temperature halo tags `field_tag` and `gradient_tag` in `[flow.thermal]` default to 101 and 102. Keep both distinct from each other and the eight flow tags. The same table accepts `iterations` and `relaxation` for deferred corrections. The defaults are one full update. Nondefault values require a higher-order temperature reconstruction or nonorthogonal diffusion correction. See the [thermal application](../solvers/solver-incompressible.md#thermal-runs) for the solve order and boundary conditions.
