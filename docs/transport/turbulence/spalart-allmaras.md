# Spalart-Allmaras (SA-neg)

SA-neg transports one scalar, `nu_tilde`. We call it $q$ below. It can become negative during an iteration. Keep its sign when you compute the fluxes and sources for the SA equation. When $q$ is negative, the model gives the flow solver zero eddy viscosity and adds a source that pushes $q$ back toward zero.

## Try one cell

Link `krona::transport_turbulence`. This example uses a simple shear flow with $\partial u/\partial y = 3$. The cell is two units from the nearest wall.

```cpp
#include <krona/transport/turbulence/models/spalart_allmaras/negative.hpp>
#include <krona/transport/turbulence/equations.hpp>

namespace turb = krona::transport::turbulence;
using SA = turb::SpalartAllmarasNegative<>;

void example() {
    const SA model;
    SA::Flow flow{2, 1, 2, {}}; // Density, molecular dynamic viscosity, wall distance, velocity gradient.
    flow.velocity_gradient.du_dy = 3;
    const SA::State state{-2, {0.25, -0.5, 1}};

    const auto mu_t = model.eddy_viscosity(flow, state); // 0
    const auto D = model.diffusivity(flow, state)[0];    // 2.55
    const auto terms = model.source_terms(flow, state);
    const auto s = terms.total();                        // About 4.62623
}
```

The first two results serve different equations. Add `mu_t` to the molecular dynamic viscosity for the momentum equation. Use `D` directly in the SA equation with velocity fluxes. It already includes molecular diffusion.

For a real mesh, use [the shared input checks](transport-turbulence.md#diagnostics) before computing cell sources. SA needs a positive molecular kinematic viscosity $\nu=\mu/\rho$ and a positive distance $d$ to the nearest wall. Both must be finite. A missing wall gives an infinite distance, so check which patches you selected. At a no-slip wall the [SA boundary view](boundary.md) sets $q=0$. Evaluate the eddy viscosity directly there. The cell source contains $1/d^2$ and has no place on that face.

## Read the source terms

The model uses the material derivative of $q$.

$$
\partial_t q+\mathbf u\cdot\nabla q
=\nabla\cdot(D\nabla q)+P+W+G,
\qquad G=\frac{c_{b2}}{\sigma}|\nabla q|^2.
$$

`terms.production` is $P$, `terms.wall` is $W$, and `terms.gradient` is $G$. All three include their signs. Add them once. In particular, $G$ stays in the cell source even when $q=0$ and its gradient is nonzero.

Let $\chi=q/\nu$ and let $\Omega$ be the [vorticity magnitude](../../numerics/numerics-viscous.md#local-kinematics). The table shows what changes when $q$ crosses zero.

| Quantity | $q \ge 0$ | $q < 0$ |
|---|---|---|
| Eddy viscosity $\mu_t$ | $\rho q f_{v1}$ | $0$ |
| Diffusion $D$ | $(\nu+q)/\sigma$ | $(\nu+q f_n)/\sigma$ |
| Production $P$ | $c_{b1}(1-f_{t2})\tilde S q$ | $c_{b1}(1-c_{t3})\Omega q$ |
| Wall term $W$ | $(c_{b1}f_{t2}/\kappa^2-c_{w1}f_w)(q/d)^2$ | $c_{w1}(q/d)^2$ |

On the negative branch, $f_n=(c_{n1}+\chi^3)/(c_{n1}-\chi^3)$. On the positive branch, the model uses

$$
f_{v1}=\frac{\chi^3}{\chi^3+c_{v1}^3},\quad
f_{v2}=1-\frac{\chi}{1+\chi f_{v1}},\quad
f_{t2}=c_{t3}\exp(-c_{t4}\chi^2).
$$

The code scales $q$ and $\nu$ by the larger of $|q|$ and $\nu$ before taking cubes. This keeps the ratio the same and avoids overflow for large $|\chi|$.

## Near a wall

Write $a=q/(\kappa d)^2$ and $\bar S=a f_{v2}$. Simply adding $\bar S$ to $\Omega$ can give a negative rate. SA-neg uses a smooth second branch when $\bar S$ gets too negative.

$$
\tilde S =
\begin{cases}
\Omega+\bar S, & \bar S\ge -c_{v2}\Omega,\\
\Omega+\dfrac{\Omega(c_{v2}^2\Omega+c_{v3}\bar S)}
{(c_{v3}-2c_{v2})\Omega-\bar S}, & \text{otherwise}.
\end{cases}
$$

The wall function uses $r=\min(a/\tilde S,10)$. If $\tilde S=0$, the code sets $r=10$ before dividing.

$$
g=r+c_{w2}(r^6-r),\qquad
f_w=g\left(\frac{1+c_{w3}^6}{g^6+c_{w3}^6}\right)^{1/6}.
$$

This is the SA-neg version in the [Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/spalart.html), with the rotation formula from Note 1(c). It keeps $f_{t2}$ and leaves out the separate trip source. See [constants.hpp](../../../include/krona/transport/turbulence/models/spalart_allmaras/constants.hpp) for the coefficients.

## Use a mass flux

Use the [common equation helper](transport-turbulence.md#equation-form-and-source-corrections) with the density gradient at the current cell. For uniform density pass a zero vector.

```cpp
const turb::Equations eq{model, turb::ConservativeTransport<>{grad_rho}};
const auto gamma = eq.diffusivity(flow, state)[0];
const auto source = eq.source(flow, state)[0];
const auto derivative = eq.source_jacobian(flow, state)(0, 0);
```

The helper returns $\Gamma=\rho D$ and $S=\rho s-D\,\nabla\rho\cdot\nabla q$, where $s=P+W+G$. This lets both flow solvers use the same SA model.

## What the derivative means

`source_jacobian` changes only $q$ in this cell. It holds the mean flow, wall distance and reconstructed gradients fixed. The gradient term therefore adds nothing to the derivative. The code differentiates the active rotation formula and uses zero slope for $r$ at and above its cap. At $q=0$ both branches give $s'=c_{b1}(1-c_{t3})\Omega$ and $D'=1/\sigma$.

Several helpers return $q f'(q)$ alongside $f(q)$. For example, differentiating $q f(q)$ gives $f(q)+q f'(q)$. Keeping that product avoids a division by a small $q$.

For mass fluxes the derivative is $\rho s'-D'\,\nabla\rho\cdot\nabla q$. It is still taken with respect to $q$. If the solver updates $\rho q$ at fixed density, divide by $\rho$ first. The [balance operator](../transport-balance.md) applies the volume and the minus sign when it adds the derivative to the matrix.
