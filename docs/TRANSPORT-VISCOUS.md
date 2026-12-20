# Compressible viscous transport

`transport::viscous::ViscousOperator` adds molecular momentum diffusion, Fourier heat transfer and viscous work to a compressible finite-volume residual and a compact Jacobian. Link `krona::transport_viscous`. The operator accepts a writable block view and an entry map. The helper `make_block_assembly_view()` is in `<krona/transport/block_assembly.hpp>`. Link `krona::linalg` when using a KRONA BSR matrix as the assembly destination.

The operator borrows a validated `transport::OperatorPlan<Exec, Real>` with a host patch catalog. Build one with `viscous::ViscousPlan` or reuse an existing `euler::EulerPlan`. Keep the plan and its mesh, connectivity and communicator alive for the operator's lifetime. Keep the input and destination arrays alive until the queued work completes. Construction checks bulk viscosity and calls the molecular model's and EOS's host validators when available. The operator uses Newtonian stress and Fourier conduction from [the local viscous module](NUMERICS-VISCOUS.md) and a molecular property model such as [TransportProperties](TRANSPORT-PROPERTIES.md).

## Contents

- [1. Inputs and outputs](#1-inputs-and-outputs)
- [2. Face discretization](#2-face-discretization)
- [3. Compact Jacobian](#3-compact-jacobian)
- [4. Example assembly](#4-example-assembly)
- [5. Split submission and completion](#5-split-submission-and-completion)

## 1. Inputs and outputs

| Input | Contract |
| --- | --- |
| Primitive pack | Five components `p,u,v,w,T`. Pressure and absolute temperature must be finite and positive. |
| Gradient pack | Fifteen components in order `3*component + axis`, with axes `x,y,z`. The operator reads the velocity and temperature gradients. Supply unlimited gradients. |
| Inner faces | The full range reads states and gradients from owned and MPI ghost cells. |
| Physical faces | The boundary calculation reads the owned state and gradients. The finalized manager must use the same mesh, local numbering and execution instance. |
| Residual and matrix | Additive outputs. The residual uses mass, x/y/z momentum and total energy in that order. The matrix differentiates the outward flux sum with respect to the corresponding conservative densities. Keep input and output storage disjoint. |

The caller clears destinations for a new assembly and prepares gradients and MPI ghosts. The physical flux uses the condition, owner primitive values and owner gradients directly. Prepare physical-face slots when the gradient method needs boundary samples. `Real` controls local arithmetic, `Accumulator` controls inner row sums and area integration, and the destination views determine stored precision. Boundary additions are atomic in the destination precision. Positive area and projected centre distances are required for the processed faces.

For an owner-oriented unit normal, let $\mathbf t=\tau\mathbf n$ be the traction and $q_n$ the outward heat flux per unit area. The outward viscous flux density is

$$F_{d,n} = (0,-\mathbf t,q_n-\mathbf u_f\cdot\mathbf t).$$

The residual subtracts the integrated outward flux. The Jacobian differentiates the positive outward flux sum. Both sides of a shared face use the same oriented flux, with opposite signs in their balances. Each rank writes its own rows. For Fourier conduction, $q_n=-\lambda\nabla T\cdot\mathbf n$. The conservative energy equation gets viscous work through this face flux.

## 2. Face discretization

For an inner face, let `d = x_N - x_O` and `h = d·n > 0`. The owner interpolation weight is `w_O = 1 - clamp((x_f - x_O)·n / h, 0, 1)`. The interpolated gradient is `g = w_O g_O + (1 - w_O) g_N`. For each velocity component and temperature,

$$\nabla_f \phi = g + n\frac{\phi_N-\phi_O-g\cdot d}{h}.$$

This retains the tangential gradient and recovers the exact gradient of an affine field when the supplied cell gradients are exact. Velocity and temperature at the face use the same interpolation plus the explicit skew correction `g·(x_f - x_O - a*d)`. If the corrected absolute temperature is inadmissible, coefficient evaluation uses the positive interpolated temperature. Pressure for the property provider is the interpolated cell pressure. Material laws evaluate at this face state. The viscous kernel derives the distance, weight and skew displacement from the cell centres, face centre and normal.

### Physical boundary faces

| Physical condition | Viscous flux |
| --- | --- |
| Isothermal wall | Prescribed wall velocity and temperature. Replaces the normal gradients using the physical boundary relations. |
| Adiabatic wall and heat-flux wall | Prescribed wall velocity and outward heat flux, including zero for adiabatic walls. Uses wall velocity in viscous work. |
| Slip wall and symmetry | Projects traction onto the normal, enforces zero heat flux and uses the physical face velocity. The normal viscous stress can contribute to momentum. |
| Supersonic and total-conditions inlet | Uses the physical inlet trace to set normal derivatives from the owner extrapolation. |
| Supersonic and pressure outlet | Outgoing flow uses zero normal derivatives of velocity and temperature, retaining the tangential gradients in the stress. At a pressure-outlet backflow, the inlet trace supplies the normal derivatives. |
| Custom physical condition | Its evaluated face trace supplies velocity and temperature for the normal derivatives. |

The boundary calculation extrapolates tangentially from the owner using `x_f - x_O - h*n`, where `h` is the normal distance to the face. The condition supplies the normal derivatives or the trace from which they are computed.

If the reconstructed face data are inadmissible, the viscous operator retries that face using cell-centred inputs for the boundary condition. The prescribed trace or heat flux still applies, and the supplied tangential gradients still enter the stress. The operator reports an error if this retry also fails.

For `HeatFluxWall`, the energy flux uses the prescribed $q_n$ directly. The base face evaluation also reconstructs a face temperature for the property law. A nonzero $q_n$ requires positive conductivity at the owner state and gives `dT/dn = -q_n/lambda(W_O)`. When the gradient stencil needs boundary slots, use `WallHeatFlux{values, properties}` as the law passed to `boundary.apply_async()`. It uses that same conversion.

Use the same conditions, geometry and evaluation time for the residual and Jacobian, and use the same EOS in the operator and boundary model.

## 3. Compact Jacobian

The Jacobian freezes the molecular coefficients and cell gradients at the current state. On an inner face it differentiates the two-point normal correction and the interpolated face velocity. Both factors in the viscous work contribute.

$$\delta(\mathbf u_f\cdot\mathbf t)= \delta\mathbf u_f\cdot\mathbf t+\mathbf u_f\cdot\delta\mathbf t.$$

The off-diagonal blocks connect neighbours by face. The derivatives are first formed in primitive variables and multiplied by [the primitive-from-conservative Jacobian](FLOW.md#state-transformation-jacobians) to obtain conservative columns.

`WallLinearization` uses analytic affine relations for no-slip walls, slip walls and symmetry. For other conditions it calls `FiniteDifferenceBoundary`, which perturbs the owner primitives and re-evaluates the boundary flux with the base face's reconstruction order, material and cell gradients. Near a switch between characteristic branches the result is a local numerical slope. Each boundary block adds to the owner diagonal.

Pass `FiniteDifferenceBoundary{}` after `time` in `add_boundary_jacobian_async()` or `add_jacobian_async()` to use probes on all patches. A custom device-callable policy at the same argument position receives `(BoundaryLinearizationInput, condition, model, properties)` and returns a `BoundaryJacobian<Real>` for the flux per unit area.

## 4. Example assembly

The example assumes the primitive and gradient ghosts are current, the caller has initialized `residual` and `target.blocks`, and `plan` is a `ViscousPlan` or `EulerPlan`. The boundary profiles are evaluated at `time`.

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

The operator can add to buffers that already contain Euler contributions.
Apply the pseudo-time diagonal and commit the complete matrix before
solving.

## 5. Split submission and completion

Use `add_inner_residual_async()` or `add_inner_jacobian_async()` with a half-open `transport::FaceRange{begin, end}`. The range `[0, n_internal_faces)` uses owned values and gradients. `[n_internal_faces, n_inner_faces)` also needs MPI ghosts. Submit the physical-boundary contribution once via the corresponding
`add_boundary_*_async()` call. The built-in boundary paths use owned inputs and can run while the interface halo exchange is in flight. Make sure any data read by custom providers are also ready. The default inner range covers all inner faces.

| Operation | Completion |
| --- | --- |
| Plan construction | Local and blocking while mesh validation completes. |
| `status.begin_async()` and `add_*_async()` | Queue local work on the plan's execution instance. |
| `status.check()` | Copies this rank's flags to the host and waits for the execution instance before checking them. |

The operator accepts a [diagnostic status](DIAGNOSTICS.md) containing `vi::DiagnosticGroup`.

The same execution instance orders preparation, residual and Jacobian contributions. Finish external producers or exchanges before their outputs are consumed. A rank that detects an error aborts the MPI job through `mpi::require`. Some output entries may already have been written when an error is detected.

See the [flow solver](SOLVER-FLOW.md) for gradient preparation and pseudo-time iteration, and the [flow application](FLOW-APPLICATION.md) for configuration.