# Compressible viscous transport

`krona::transport::viscous::ViscousOperator` adds Newtonian momentum diffusion, Fourier heat conduction, and viscous work to a compressible finite-volume residual and a compact 5×5 BSR Jacobian.

Link `krona::transport_viscous`. Link `krona::linalg` and include `<krona/transport/block_assembly.hpp>` when assembling into a KRONA `BsrMatrix`. Constitutive laws live in [NUMERICS-VISCOUS.md](../numerics/numerics-viscous.md); molecular property models live in [TRANSPORT-PROPERTIES.md](transport-properties.md).

## Contents

- [1. Variables, signs, and ownership](#1-variables-signs-and-ownership)
- [2. Inputs and quick start](#2-inputs-and-quick-start)
- [3. Face discretization](#3-face-discretization)
- [4. Compact Jacobian](#4-compact-jacobian)
- [5. Split ranges and completion](#5-split-ranges-and-completion)

## 1. Variables, signs, and ownership

For an owner-oriented unit normal $\mathbf n$, let $\mathbf t = \tau\mathbf n$ be the viscous traction and $q_n = -\lambda\nabla T\cdot\mathbf n$ the outward heat flux per unit area. The outward viscous flux density is:

$$F_{d,n} = (0,\; -\mathbf t,\; q_n - \mathbf u_f \cdot \mathbf t).$$

- **Residual** subtracts the area-integrated outward flux ($R_i \mathrel{-}= A_f F_{d,n}$).
- **Jacobian** differentiates the positive outward flux sum with respect to conservative densities $(\rho, \rho u, \rho v, \rho w, \rho E)$.
- Mass equation entries are always zero (no molecular mass diffusion).
- All outputs are **additive** — zero them once before a new assembly.

`ViscousOperator` **borrows** a `const OperatorPlan<Exec, Real>&` with a host patch catalog (build a `viscous::ViscousPlan` or reuse an `euler::EulerPlan`); passing a temporary plan is deleted. Keep the plan, mesh, connectivity, communicator, and all input/output buffers alive until queued kernels complete. On construction, it validates `bulk >= 0` (finite) and calls `properties.validate()` and `eos.validate()` when available.

## 2. Inputs and quick start

| Input / output | Contract |
| --- | --- |
| Primitive pack | 5 components `p, u, v, w, T`. `p` and `T` must be finite and positive. |
| Gradient pack | 15 components ordered as `3 * component + axis` (`x, y, z`). Pass **unlimited** cell gradients; velocity and temperature gradients are read. |
| Inner faces | Full range reads values and gradients on owned and MPI ghost cells (`n_cells`). |
| Physical faces | Reads owned state and gradients directly (no boundary-slot read here; fill boundary slots only if your gradient method needs them). |
| Residual / matrix | Writable 5-component residual (`n_own`) or 5×5 BSR block view + entry map. Keep inputs disjoint from outputs. |

`Real` sets local arithmetic precision, `Accumulator` (default `AccumulationReal`) controls inner row sums and area scaling, and destination views set stored precision. Boundary updates are atomic in the destination precision.

```cpp
#include <krona/transport/viscous/operator.hpp>

namespace vi = krona::transport::viscous;

const vi::ViscousOperator viscous{plan, properties, gas};
vi::AssemblyStatus<Exec> status(exec);

status.begin_async();
viscous.add_residual_async(values, gradients, residual, boundary, status, time);
viscous.add_jacobian_async(values, gradients, target, boundary, status, time);
status.check();
```

You can add into buffers that already contain Euler contributions, then add the pseudo-time diagonal and commit before solving. The boundary manager must be finalized, use the same mesh/patch catalog and execution instance as `plan`, and use the same EOS as the operator.

## 3. Face discretization

### Inner faces

With $\mathbf d = \mathbf x_N - \mathbf x_O$ and $h = \mathbf d\cdot\mathbf n > 0$, the owner interpolation weight is:

$$w_O = 1 - \operatorname{clamp}\!\left(\frac{(\mathbf x_f - \mathbf x_O)\cdot\mathbf n}{h},\; 0,\; 1\right).$$

Cell gradients interpolate as $\mathbf g = w_O\mathbf g_O + (1 - w_O)\mathbf g_N$, and each velocity component and temperature uses the corrected face gradient:

$$\nabla_f \phi = \mathbf g + \mathbf n\,\frac{\phi_N - \phi_O - \mathbf g\cdot\mathbf d}{h}.$$

Velocity and temperature at the face add the skew correction $\mathbf g\cdot(\mathbf x_f - \mathbf x_O - (1 - w_O)\mathbf d)$. If skew extrapolation yields a nonpositive temperature, material properties fall back to the interpolated temperature. Pressure for property evaluation is interpolated directly from the cell centres.

### Physical boundary faces

| Condition | Viscous treatment |
| --- | --- |
| `IsothermalWall` | Prescribed wall velocity and temperature replace normal gradients. |
| `AdiabaticWall`, `HeatFluxWall` | Prescribed wall velocity and outward heat flux (`0` for adiabatic); wall velocity enters viscous work. |
| `SlipWall`, `Symmetry` | Projects traction onto the normal, sets zero heat flux, uses physical face velocity. |
| `SupersonicInlet`, `TotalConditionsInlet` | Uses the inlet trace to set normal derivatives from owner extrapolation. |
| `SupersonicOutlet`, `FarField` | Zero normal derivatives of velocity and temperature (tangential gradients stay in the stress). |
| `PressureOutlet` | Zero normal derivatives on outflow; inlet trace on backflow. |
| Custom condition | Uses its evaluated face trace to compute normal derivatives. |

The boundary calculation extrapolates tangentially from the owner along $\mathbf x_f - \mathbf x_O - h\mathbf n$. If the extrapolated state or resulting gradients are inadmissible, it retries once with zero tangential extrapolation (first-order); if that also fails, it flags `BoundaryFace`.

For `HeatFluxWall`, the energy flux uses the prescribed $q_n$ directly. A nonzero $q_n$ requires positive conductivity at the owner state to compute `dT/dn = -q_n / lambda(W_O)` for property evaluation. When your gradient stencil needs boundary slots, pass `vi::WallHeatFlux{values, properties}` to `boundary.apply_async()`.

## 4. Compact Jacobian

The Jacobian freezes molecular coefficients and cell gradients at the current state.

- **Inner faces:** differentiates the two-point normal correction and interpolated face velocity, including both terms of viscous work:

  $$\delta(\mathbf u_f \cdot \mathbf t) = \delta\mathbf u_f \cdot \mathbf t + \mathbf u_f \cdot \delta\mathbf t.$$

  Derivatives are formed in primitive variables and converted to conservative columns with [`primitive_from_conservative_jacobian()`](../flow/flow.md#3-state-transformation-jacobians).
- **Physical boundaries:** default `WallLinearization` uses analytic affine relations for no-slip, slip, and symmetry walls, and falls back to `FiniteDifferenceBoundary` elsewhere. `FiniteDifferenceBoundary` perturbs owner primitives while keeping material, gradients, and reconstruction order fixed.
- **Custom boundary policy:** pass it after `time` in `add_boundary_jacobian_async()` or `add_jacobian_async()` (or pass `vi::FiniteDifferenceBoundary{}` to probe all patches). It receives `(BoundaryLinearizationInput, condition, model, properties)` and returns `BoundaryJacobian<Real>`.

## 5. Split ranges and completion

Use `add_inner_residual_async()` / `add_inner_jacobian_async()` with a half-open `transport::FaceRange{begin, end}` (`end = -1` extends to `n_inner_faces`):

- `[0, n_internal_faces)` reads only owned values and gradients.
- `[n_internal_faces, n_inner_faces)` also requires current MPI ghosts.
- Call `add_boundary_*_async()` once per contribution; built-in boundary paths read only owned data and can overlap with interface halo exchanges.

| Operation | Completion |
| --- | --- |
| `ViscousPlan(...)` / `EulerPlan(...)` | Blocking local mesh validation; no MPI collective. |
| `status.begin_async()`, `add_*_async()` | Queue local kernels on `plan`'s execution instance. |
| `status.check()` | Copies flags, fences the execution instance, and aborts via `mpi::require` on error. |

Wrap submissions in one `begin_async()` → `add_*_async()` → `check()` batch on the same execution instance (using `vi::AssemblyStatus<Exec>` or a shared `diagnostics::Status` containing `vi::DiagnosticGroup`). Failed batches are not rolled back.

See [SOLVER-FLOW.md](../solvers/solver-flow.md) for gradient preparation and pseudo-time iteration, and [FLOW-APPLICATION.md](../solvers/flow-application.md) for configuration.
