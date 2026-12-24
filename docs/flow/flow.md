# Flow states and fluxes

`krona::flow` defines the shared state and flux structs for compressible flow, converts between conservative densities and `(rho, u, e)`, and provides the 5×5 state-transformation Jacobians between conservative and primitive variables.

Link `krona::flow` in CMake and include the header for the type or function you use. The pointwise state and flux functions run inline on host or device.

| Header | Main API | Contents |
| --- | --- | --- |
| `<krona/flow/primitive.hpp>` | `Primitive<Real, Thermal>` | `pressure`, `velocity` (plus `temperature` when `Thermal == true`). |
| `<krona/flow/conservative.hpp>` | `Conservative<Scalar>`, `InternalEnergyState<Scalar>`, `to_conservative()`, `try_split_conservative()` | Conserved densities and conversions to/from `(rho, u, e)`. |
| `<krona/flow/flux.hpp>` | `Flux<Real = ComputeReal>` | `mass`, `momentum`, `energy` flux per unit face area. |
| `<krona/flow/primitive_fields.hpp>` | `PrimitiveViews`, `primitive_components()`, `primitive_views()` | Borrowed component views for reading and writing primitive states. |
| `<krona/flow/initial_state.hpp>` | `initialize_from_primitive()` | Initializes the owned primitive and conservative fields from a device sampler and an equation of state. |
| `<krona/flow/state_jacobian.hpp>` | `primitive_from_conservative_jacobian()`, `conservative_from_primitive_jacobian()` | 5×5 `math::Matrix5<Real>` derivatives between $U$ and $W$. |

`Conservative` and `Flux` both support componentwise `+`, `-`, and scalar `*`. Velocity and momentum use `math::Vector3`.

## Contents

- [1. From specific quantities to conservative densities](#1-from-specific-quantities-to-conservative-densities)
- [2. From conservative densities to thermodynamic inputs](#2-from-conservative-densities-to-thermodynamic-inputs)
- [3. State transformation Jacobians](#3-state-transformation-jacobians)
- [4. Initialize state fields](#4-initialize-state-fields)

## 1. From specific quantities to conservative densities

```cpp
const auto U = krona::flow::to_conservative(rho, velocity, e);
```

Computes:

- `density = rho`
- `momentum = rho * velocity`
- `total_energy_density = rho * (e + |velocity|^2 / 2)`

Pass finite inputs with positive `rho` and a specific internal energy `e` matching the EOS energy reference. The function performs no validation; check finiteness/overflow if your caller requires it.

## 2. From conservative densities to thermodynamic inputs

`try_split_conservative(U, local)` recovers `rho`, `velocity = momentum / rho`, and `internal_energy = total_energy_density / rho - |velocity|^2 / 2`. It returns `false` (leaving `local` unchanged) if `rho <= 0` or if any input, intermediate, or output is nonfinite.

```cpp
#include <krona/flow/conservative.hpp>
#include <krona/thermodynamics/ideal_gas.hpp>

namespace flow = krona::flow;
namespace thermo = krona::thermodynamics;

flow::InternalEnergyState<double> local;
thermo::AcousticState<double> acoustic;
// `gas` is a validated thermo::IdealGas<double>, `U` is a flow::Conservative<double>.
if (flow::try_split_conservative(U, local) &&
    gas.try_acoustic_from_rhoe(local.density, local.internal_energy, acoustic)) {
    // Use local.velocity, acoustic.pressure, and acoustic.temperature.
}
```

Negative `internal_energy` is allowed here (valid for shifted energy references); your EOS decides whether `(density, internal_energy)` is admissible.

## 3. State transformation Jacobians

Include `<krona/flow/state_jacobian.hpp>`. Both functions take a `flow::InternalEnergyState<R>` (with positive `rho` and an admissible `e`) and an `eos` providing `rhoe_derivatives(rho, e)`, and return a `math::Matrix5<R>` (row = output, column = input).

Variable ordering:

$$
U = (\rho,\, \rho u,\, \rho v,\, \rho w,\, \mathcal{E}), \qquad
W = (p,\, u,\, v,\, w,\, T), \qquad
\mathcal{E} = \rho E = \rho\left(e + \tfrac{1}{2}|\mathbf{u}|^2\right).
$$

The EOS derivative block is:

$$
B = \frac{\partial(p, T)}{\partial(\rho, e)} =
\begin{bmatrix}
p_\rho & p_e \\
T_\rho & T_e
\end{bmatrix}
=
\begin{bmatrix}
(\partial p/\partial\rho)_e & (\partial p/\partial e)_\rho \\
(\partial T/\partial\rho)_e & (\partial T/\partial e)_\rho
\end{bmatrix}.
$$

For a calorically perfect gas ($p = (\gamma - 1)\rho e$, $T = e / c_v$): $p_\rho = (\gamma - 1)e$, $p_e = (\gamma - 1)\rho$, $T_\rho = 0$, $T_e = 1/c_v$.

### Conservative to primitive (`primitive_from_conservative_jacobian`)

Computes $\partial W / \partial U$. Setting $\chi = \tfrac{1}{2}(u^2 + v^2 + w^2) - e$, with rows $(p, u, v, w, T)$ and columns $(\rho, \rho u, \rho v, \rho w, \rho E)$:

$$
\frac{\partial W}{\partial U} =
\begin{bmatrix}
p_\rho + \dfrac{p_e}{\rho}\chi & -\dfrac{p_e u}{\rho} & -\dfrac{p_e v}{\rho} & -\dfrac{p_e w}{\rho} & \dfrac{p_e}{\rho} \\[6pt]
-\dfrac{u}{\rho} & \dfrac{1}{\rho} & 0 & 0 & 0 \\[6pt]
-\dfrac{v}{\rho} & 0 & \dfrac{1}{\rho} & 0 & 0 \\[6pt]
-\dfrac{w}{\rho} & 0 & 0 & \dfrac{1}{\rho} & 0 \\[6pt]
T_\rho + \dfrac{T_e}{\rho}\chi & -\dfrac{T_e u}{\rho} & -\dfrac{T_e v}{\rho} & -\dfrac{T_e w}{\rho} & \dfrac{T_e}{\rho}
\end{bmatrix}.
$$

The $\chi$ terms appear in column 0 because varying $\rho$ at fixed momentum and total energy density changes the specific internal energy $e$.

### Primitive to conservative (`conservative_from_primitive_jacobian`)

Computes $\partial U / \partial W$ by inverting the $2\times 2$ EOS block $B$ (so $B$ must be invertible at the given state):

$$
B^{-1} = \frac{\partial(\rho, e)}{\partial(p, T)} =
\begin{bmatrix}
\rho_p & \rho_T \\
e_p & e_T
\end{bmatrix}.
$$

With rows $(\rho, \rho u, \rho v, \rho w, \rho E)$ and columns $(p, u, v, w, T)$:

$$
\frac{\partial U}{\partial W} =
\begin{bmatrix}
\rho_p & 0 & 0 & 0 & \rho_T \\[4pt]
u\rho_p & \rho & 0 & 0 & u\rho_T \\[4pt]
v\rho_p & 0 & \rho & 0 & v\rho_T \\[4pt]
w\rho_p & 0 & 0 & \rho & w\rho_T \\[4pt]
E\rho_p + \rho e_p & \rho u & \rho v & \rho w & E\rho_T + \rho e_T
\end{bmatrix}.
$$

For the single-state physical Euler flux Jacobian $\partial F_n / \partial U$, see [NUMERICS-RIEMANN.md](../numerics/numerics-riemann.md#8-physical-flux-jacobian).

## 4. Initialize state fields

`initialize_from_primitive(exec, conserved, primitives, eos, initial)` calls `initial(cell)` on the supplied execution space for each owned cell. The sampler returns pressure, velocity and temperature as a thermal `Primitive`. The EOS supplies density and specific internal energy. The helper writes both packs and waits for validation before returning. It aborts the MPI job if a state cannot be converted or stored.

Pass a writable conservative pack in density, three momentum components and energy density order. Its length sets the number of owned cells. The writable primitive pack takes pressure, three velocity components and temperature in that order. Any ghost or boundary slots after the owned entries remain untouched.
