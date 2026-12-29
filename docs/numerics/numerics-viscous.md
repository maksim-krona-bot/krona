# Local viscous transport

`krona::numerics::viscous` evaluates 3D isotropic Newtonian viscous stress, Fourier heat flux, viscous dissipation, and total-energy viscous fluxes at a single point.

| Header | Contents |
| --- | --- |
| `krona/numerics/viscous/types.hpp` | `VelocityGradient`, `SymmetricStress`, `Traction`, `SurfaceTransport`, `Status`, `Result` |
| `krona/numerics/viscous/constitutive.hpp` | `NewtonianStress`, `project_traction`, `FourierHeatFlux`, `surface_transport` |
| `krona/numerics/viscous/flux.hpp` | `outward_flux`, `rhs_flux`, `integrated_outward_flux` (includes the headers above) |

```cpp
#include <krona/numerics/viscous/flux.hpp>
namespace viscous = krona::numerics::viscous;
using Real = krona::ComputeReal;
```

## Contents

- [1. Formulas and sign conventions](#1-formulas-and-sign-conventions)
- [2. Inputs and velocity-gradient layout](#2-inputs-and-velocity-gradient-layout)
- [3. Stress and traction](#3-stress-and-traction)
- [4. Heat flux and surface transport](#4-heat-flux-and-surface-transport)
- [5. Total-energy flux adapters](#5-total-energy-flux-adapters)
- [6. Viscous dissipation](#6-viscous-dissipation)
- [7. Status codes, execution, and limits](#7-status-codes-execution-and-limits)

## 1. Formulas and sign conventions

For divergence $\theta = \nabla \cdot \mathbf{u}$, dynamic shear viscosity $\mu$ (`mu`), bulk viscosity $\zeta$ (`bulk`), thermal conductivity $\lambda$, and unit normal $\mathbf{n}$ (pointing owner → neighbor, or outward on a boundary):

$$\tau = \mu\left[\nabla\mathbf{u} + (\nabla\mathbf{u})^T - \tfrac{2}{3}\theta I\right] + \zeta\theta I, \qquad \mathbf{t} = \tau\mathbf{n}, \qquad q_n = -\lambda\nabla T \cdot \mathbf{n}.$$

- **Bulk viscosity:** `bulk = 0` (default) is Stokes' hypothesis, not incompressibility. Do not pass the alternative second viscosity $\zeta - \frac{2}{3}\mu$ as `bulk`.
- **Pressure** is excluded from `SymmetricStress` (it belongs to the inviscid flux).
- **Signs:** `traction` is $\tau\mathbf{n}$ (**not** the outward diffusive momentum flux, which is $-\tau\mathbf{n}$). Positive $q_n$ removes heat from the cell.
- **Units:** consistent dimensional or nondimensional inputs (no conversion). In SI: stress/traction `Pa`, $\mu$ / $\zeta$ `Pa·s`, $\lambda$ `W/(m·K)`, heat/energy flux density `W/m²`, dissipation `W/m³`.

## 2. Inputs and velocity-gradient layout

`VelocityGradient<Real>` stores derivatives in row order (`g_ij = ∂u_i/∂x_j`):

```cpp
viscous::VelocityGradient<Real> g{
    du_dx, du_dy, du_dz,
    dv_dx, dv_dy, dv_dz,
    dw_dx, dw_dy, dw_dz
};
// Or from three Cartesian gradient vectors exposing .x, .y, .z:
const auto g2 = viscous::velocity_gradient<Real>(grad_u, grad_v, grad_w);
```

Normal, velocity, and temperature-gradient arguments can be any simple structs with `.x`, `.y`, `.z` members; they are copied and cast to `Real` without borrowing arrays. Normal components must be floating-point and unit length within `128 * (eps(Real) + eps(Stored))`.

### Local kinematics

Include `<krona/numerics/viscous/kinematics.hpp>` for device-callable functions of a velocity gradient $G_{ij}=\partial u_i/\partial x_j$.
The functions use the precision of the supplied gradient. Check `isfinite(g)` before evaluation when the data may be invalid.

| Function | Result |
|---|---|
| `divergence(g)` | $\mathrm{tr}(G)$ |
| `strain_rate(g)` | $S=(G+G^T)/2$ as a symmetric tensor, including expansion |
| `rotation_rate(g)` | $W=(G-G^T)/2$ as a skew-symmetric matrix |
| `strain_magnitude_squared(g)` | $2S:S$ |
| `rotation_magnitude_squared(g)` | $2W:W=|\nabla\times u|^2$ |

`strain_magnitude` and `rotation_magnitude` return the square roots. In simple shear both magnitudes equal the absolute shear rate. For rigid rotation the strain vanishes and the rotation magnitude equals twice the angular speed.

## 3. Stress and traction

```cpp
const viscous::NewtonianStress law{};
const auto stress   = law(g, mu);                  // bulk defaults to 0
const auto traction = law.traction(g, normal, mu, bulk);

if (traction.valid()) {
    // traction.value has .x, .y, .z (math::Vector3<Real>)
}
```

- `stress.value` is `math::SymmetricTensor3<Real>` with `.xx`, `.yy`, `.zz`, `.xy`, `.xz`, `.yz` (true tensor entries, not doubled engineering shear).
- `law.traction(...)` computes $\tau\mathbf{n}$ directly without validating an intermediate stress result.
- To project an existing stress tensor (either `SymmetricStress<Real>` or `Result<SymmetricStress<Real>>`), call `viscous::project_traction(stress, normal)`.
- This path needs no density, pressure, EOS, or temperature—it works for incompressible/SIMPLE and coupled solvers alike.

## 4. Heat flux and surface transport

```cpp
const auto heat    = viscous::FourierHeatFlux{}.template operator()<Real>(grad_T, normal, k);
const auto surface = viscous::surface_transport(traction, heat);
```

- `FourierHeatFlux` defaults to `ComputeReal`; specify `<Real>` explicitly for another type. For a pre-projected derivative $\nabla T \cdot \mathbf{n}$, use `FourierHeatFlux{}.from_normal_gradient(dT_dn, k)` (deduces `R` from both arguments).
- `surface.value` holds `{traction, outward_heat_flux}` (both per unit area). `surface_transport` propagates the first failure and checks finiteness.
- Omit `heat` for nonthermal flows: `viscous::surface_transport(traction)` sets $q_n = 0$.
- For a prescribed outward boundary heat flux, pass `viscous::Result<Real>{prescribed_qn}` as the second argument.

## 5. Total-energy flux adapters

The caller picks any aggregate `Flux` constructible from `{mass, {mx, my, mz}, energy}` with `.mass`, `.momentum.{x,y,z}`, and `.energy` all of type `Real` (typically `krona::flow::Flux<Real>`):

```cpp
#include <krona/flow/flux.hpp>
using Flux = krona::flow::Flux<Real>;

const auto fv = viscous::outward_flux<Flux>(surface, face_velocity);
if (fv.valid()) {
    const auto total_outward = inviscid.flux + fv.value;
}
const auto fv_int = viscous::integrated_outward_flux<Flux>(surface, face_velocity, face_area);
```

| Function | Balance convention | Returned flux `(mass, momentum, energy)` |
| --- | --- | --- |
| `outward_flux<Flux>(surface, u)` | $\partial_t U + \nabla\cdot(F_{\mathrm{inv}} + F_{\mathrm{diff}}) = 0$ | $(0,\; -\mathbf{t},\; q_n - \mathbf{u}\cdot\mathbf{t})$ |
| `rhs_flux<Flux>(surface, u)` | $\partial_t U + \nabla\cdot F_{\mathrm{inv}} = \nabla\cdot F_{\mathrm{visc}}$ | $(0,\; \mathbf{t},\; \mathbf{u}\cdot\mathbf{t} - q_n)$ |
| `integrated_outward_flux<Flux>(surface, u, area)` | Same as `outward_flux`, multiplied by `area` | `area * outward_flux` (`area > 0`, finite) |

Never add `rhs_flux` to an outward inviscid flux. Pass the **face velocity** used for viscous work (for example, the wall trace on a boundary). `integrated_outward_flux` validates `area` first, then multiplies once without constructing an area vector.

## 6. Viscous dissipation

```cpp
const auto phi = viscous::NewtonianStress{}.dissipation(g, mu, bulk);
```

Computes the nonnegative source density $\Phi = \tau : \nabla\mathbf{u} = 2\mu D_{\mathrm{dev}} : D_{\mathrm{dev}} + \zeta\theta^2$, where $D = \frac{1}{2}(\nabla\mathbf{u} + (\nabla\mathbf{u})^T)$. Rigid rotation yields zero. Multiply by cell volume if integrating over a cell.

Do **not** add $\Phi$ to a conservative total-energy equation that already includes the viscous work term $\mathbf{u}\cdot\mathbf{t}$ in the face flux.

## 7. Status codes, execution, and limits

Every function returns `Result<T>` with `.value`, `.status`, and `.valid()` (`status == Status::Success`). Failures fill numeric fields with quiet `NaN` and never abort or substitute zero.

| `Status` | Cause |
| --- | --- |
| `InvalidGradient` | Nonfinite velocity or temperature gradient (checked even when coefficient is `0`). |
| `InvalidCoefficient` | Negative or nonfinite `mu`, `bulk`, or conductivity (`0` is allowed). |
| `InvalidNormal` | Nonfinite or nonunit normal. |
| `InvalidStress` | Nonfinite tensor passed to `project_traction`. |
| `InvalidVelocity` | Nonfinite velocity passed to a flux adapter. |
| `InvalidArea` | Nonpositive or nonfinite area passed to `integrated_outward_flux`. |
| `NonfiniteResult` | Overflow or nonfinite computed output. |

`mu`, `bulk`, `conductivity`, and `area` take `std::type_identity_t<R>` (except `from_normal_gradient`), so literals convert cleanly to `R`.

- **Execution:** stateless, allocation-free, `KOKKOS_INLINE_FUNCTION` calls—safe inside any host or device kernel. No MPI, fences, or internal kernel launches.
- **Out of scope:** EOS evaluation, property interpolation, gradient reconstruction, boundary conditions, matrix/residual assembly, Jacobians, time-step selection, anisotropic conduction, mixture diffusion, and non-Newtonian laws.

See [Viscous transport](../transport/transport-viscous.md) for face discretization and operator assembly.
