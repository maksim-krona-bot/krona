# Time derivatives

`<krona/numerics/time/scheme.hpp>` defines `numerics::time::Scheme` for steady flow, backward Euler and BDF2. The compressible and incompressible flow solvers report the actual scheme used for each accepted physical step.

`numerics/time/derivative.hpp` computes weights for implicit time derivatives using first-order Backward Euler or second-order BDF2 (equal or variable step). It does not advance solutions, store history, or assemble matrices.

```cpp
#include <krona/numerics/time/derivative.hpp>
namespace nt = krona::numerics::time;
```

## Contents

- [1. Coefficients and ordering](#1-coefficients-and-ordering)
- [2. Example](#2-example)
- [3. Custom coefficients and validation](#3-custom-coefficients-and-validation)
- [4. Execution and ownership](#4-execution-and-ownership)

## 1. Coefficients and ordering

`Derivative<Real, History>` stores `History + 1` weights in `weights`:

$$\left.\frac{dq}{dt}\right|_{n+1} \approx w_0 q^{n+1} + w_1 q^n + w_2 q^{n-1} + \cdots$$

- `weights[0]` multiplies the new unknown `q^(n+1)`; remaining entries multiply old values, **newest first**.
- `history_size` counts old layers only (excluding `q^(n+1)`).
- Weights already include `1/dt` (units of `1/time`) — do not divide by `dt` again.

| Call | Old layers | Weights |
| --- | --- | --- |
| `BackwardEuler{}.coefficients(dt)` | `q^n` | `{1/dt, -1/dt}` |
| `Bdf2{}.coefficients(dt)` | `q^n`, `q^(n-1)` | `{3/(2*dt), -2/dt, 1/(2*dt)}` (equal steps) |
| `Bdf2{}.coefficients(dt, previous_dt)` | `q^n`, `q^(n-1)` | `{(1+f)/dt, -(1/dt + 1/previous_dt), f/previous_dt}` with `f = dt / (dt + previous_dt)` |

Here `dt = t^(n+1) - t^n` and `previous_dt = t^n - t^(n-1)`. Variable-step BDF2 computes `f` via the ratio `r = dt / previous_dt` to avoid forming `dt + previous_dt` directly. Both arguments must share the same floating-point type, which sets `Real`.

## 2. Example

Variable-step BDF2 on `q(t) = t*t` at `t = -0.2, 0, 0.1` (exact for quadratics):

```cpp
const double dt = 0.1, previous_dt = 0.2;
const auto d = nt::Bdf2{}.coefficients(dt, previous_dt);

const double dq_dt = d.weights[0]*0.01   // q^(n+1)
                   + d.weights[1]*0.0    // q^n
                   + d.weights[2]*0.04;  // q^(n-1)
// dq_dt ~= 0.2
```

Compute the weights once on the host whenever step sizes change, and capture `Derivative` by value in kernels (or pass it to `krona::transport::transient`).

Startup and history rotation are up to the caller (use Backward Euler for the first step). There is no automatic scheme selection, error estimator, step acceptance, or step-ratio limit.

## 3. Custom coefficients and validation

You can construct `Derivative<Real, History>` directly (`Real` floating-point, `History > 0`). For implicit consumers, keep weights finite with `weights[0] > 0` and `sum(weights) = 0` so constants are preserved.

Direct construction skips runtime checks. The factories check finite positive step sizes, finite resulting weights, and `weights[0] > 0` (variable-step BDF2 also checks `dt / previous_dt` is finite and positive). They do not check the weight sum explicitly.

## 4. Execution and ownership

The factories run synchronously on the host with no dynamic allocation, kernels, MPI calls, or fences. `Derivative` owns a small `Kokkos::Array<Real, History + 1>` and borrows no field buffers.
