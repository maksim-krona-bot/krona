# Turbulence model infrastructure

The header-only target `krona::transport_turbulence` provides local closures, equation transformations, borrowed field access and diagnostics. The calling solver chooses the closure, supplies the mean flow and owns the coupling iteration. A laminar solver can keep using its ordinary property and diffusion providers without constructing any turbulence objects.

```cpp
#include <krona/transport/turbulence/equations.hpp>
#include <krona/transport/turbulence/fields.hpp>
#include <krona/transport/turbulence/diagnostics.hpp>
namespace turb = krona::transport::turbulence;
```

For a working example, see [Spalart-Allmaras (SA-neg)](spalart-allmaras.md). It shows how to use the same model with a velocity flux or a mass flux.

See [SIMPLE with Spalart-Allmaras](../../solvers/solver-turbulence.md) for the coupled iteration and time stepping.

See [turbulence boundary conditions](boundary.md) for wall values, inlet profiles and outlet backflow.

## Local model

A model is a device-copyable value containing its constants. It satisfies `turb::Model` and provides `real_type`, a positive compile-time `equations` count, a native `form` and a named local `State`. Model methods are `const` and `KOKKOS_INLINE_FUNCTION`. They operate on one point without a cell index, mesh, EOS, linear system or communication.

`FlowState<Real>` carries density, **molecular** dynamic viscosity, distance to the nearest wall and the [velocity gradient](../../numerics/numerics-viscous.md#local-kinematics). The model owns the meaning and admissible range of each specific variable in `State`. For instance, a signed transported variable may yield zero eddy viscosity. The calling code must preserve that variable when evaluating its own transport equation.

| Call on a model `m` of type `M` | Result |
|---|---|
| `m.admissible(flow, state)` | Model-specific input check, including wall distance when required |
| `m.eddy_viscosity(flow, state)` | Dynamic eddy viscosity in both transport forms |
| `m.diffusivity(flow, state)` | `Values<M>` with one isotropic coefficient per equation |
| `m.source(flow, state)` | `Values<M>` in the native equation units |
| `m.source_jacobian(flow, state)` | `Jacobian<M>` with entry $(i,j)$ equal to $\partial s_i/\partial q_j$ |

`Values<M>` is a fixed-size Kokkos array. `Jacobian<M>` is a square `math::StaticMatrix`. Both use the model's arithmetic type and the same equation order. The local derivative holds flow and reconstructed gradients fixed. A model using an approximate implicit derivative must document which terms it freezes.

## Equation form and source corrections

Create the equation object at the evaluation point. The following expressions use the same model and local state.

```cpp
const turb::Equations native{model};
const turb::Equations conservative{model, turb::ConservativeTransport<Real>{grad_rho}};
const auto gamma = conservative.diffusivity(flow, state);
const auto source = conservative.source(flow, state);
const auto jacobian = conservative.source_jacobian(flow, state);
```

`NativeTransport` uses `M::form` unchanged. For `Form::Kinematic` the model supplies $D_i$ and $s_i$ in

$$
\frac{D q_i}{D t}=\nabla\cdot(D_i\nabla q_i)+s_i.
$$

`ConservativeTransport` uses continuity and the product rule to express this equation as

$$
\partial_t(\rho q_i)+\nabla\cdot(\rho \mathbf u q_i)
=\nabla\cdot(\Gamma_i\nabla q_i)+S_i,
\qquad
\Gamma_i=\rho D_i,\quad S_i=\rho s_i-D_i P_i,
\quad P_i=\nabla\rho\cdot\nabla q_i.
$$

Supply the physical density gradient, or a zero vector for uniform density. Conversion reads `state.gradient(i)` for $\nabla q_i$. The derivative also uses `model.diffusivity_jacobian(flow, state)`, a `Jacobian<M>` containing $\partial D_i/\partial q_j$.

$$
\frac{\partial S_i}{\partial q_j}
=\rho\frac{\partial s_i}{\partial q_j}-P_i\frac{\partial D_i}{\partial q_j}.
$$

A `Form::Conservative` model already supplies $\Gamma_i$ and $S_i$. Both transport choices pass these quantities through unchanged. Such models need neither gradient lookup by index nor a diffusivity derivative for this transformation.

The default `NoCompressibilityCorrection` leaves the native source unchanged, including in variable-density flow. To modify production or destruction, pass a third argument to `Equations`. This local policy holds its extra inputs and returns the corrected native vector from `source(flow, state, values)` and its corresponding matrix from `source_jacobian(flow, state, jacobian)`. Both calls precede density weighting. The product rule applies independently of this policy.

## Fields and assembly

The solver owns one `fields::FieldStorage<StorageReal, 1, Exec>` and one three-component gradient field per variable. A stored dynamic eddy viscosity uses a separate scalar field. Use `FieldLocation::CellExtnd` for owned cells, ghosts and the boundary-face tail. The mesh supplies wall distance for cells only. Apply the boundary law in boundary slots. State variables, gradients and model coefficients must refer to the same iterate.

```cpp
const turb::VariableFields data{
    krona::fields::pack(x.view(), y.view()),
    krona::fields::pack(grad_x.view(), grad_y.view())};
data.validate<Exec>(required_entries);
```

Each gradient contributes three components in Cartesian order. Read `data.value<I>(cell)` and `data.gradient<I>(cell)` inside a kernel to construct the model's named state. The optional second template argument selects the local arithmetic type, defaulting to `ComputeReal`. Packs borrow their original storage and strides. Keep the storage alive and complete the required halo and boundary updates before sampling it.

For mass flux convection, supply conservative coefficients and sources. For a velocity flux use compatible kinematic units. The caller selects the face interpolation rule for each equation coefficient. Use [property and coefficient sums](../transport-properties.md#combining-contributions) for additive contributions to mean-flow fluxes.

Return the local source vector from a cell provider passed to [`SourceOperator::add_components_async`](../transport-balance.md). Its Jacobian provider returns the local matrix to `add_jacobian_async`. The operator adds $V S$ to the residual and $-V\,\partial S/\partial q$ to the diagonal block. Apply the chain rule in the provider if the unknown is $\rho q$ instead of $q$.

## Diagnostics

Register `DiagnosticGroup<M>` in a `diagnostics::Status` batch. In each thread use `diagnostics::DeviceErrors` with a fresh local failure flag and the group's device flags. Call `check_inputs(model, flow, state, errors)` before evaluation. The shared checks require positive density, nonnegative molecular viscosity and finite coefficients and velocity derivatives. A model may require strictly positive viscosity or finite wall distance through `admissible` and supply a static `state_error` message.

Use `check_coefficient(value, slot, errors)` with `Error::Viscosity` or `Error::Diffusivity` before publishing a coefficient. Skip failed evaluations and call `status.check()` on the host after the batch. The balance operator checks sources, derivatives and integrated values through its own group.

## Wall quantities

Include `<krona/transport/turbulence/wall_units.hpp>` to evaluate one resolved no-slip face.
Pass the velocity gradient at the face, the outward unit normal, the normal distance from the
owner centre to that face, the wall density and the molecular dynamic viscosity.
The boundary gradient already includes the prescribed face velocity, even at a moving wall.

`wall_units` returns the shear vector **on the wall**, the friction velocity and the owner height in wall units.
For outward normal $n$, Newtonian stress $\tau$ and normal distance $h$,

$$
\tau_w = -(I-n n^T)\tau n, \qquad
u_\tau = \sqrt{\|\tau_w\|/\rho}, \qquad
y^+ = \rho u_\tau h / \mu .
$$

Use the distance to this face for $h$. At a corner, two faces of the same cell can have
different heights. The SA source still uses the distance to the nearest wall.
Check `valid` before using the result. A wall at rest with zero shear has valid zero values.
