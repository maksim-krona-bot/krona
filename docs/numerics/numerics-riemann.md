# Riemann solvers

`<krona/numerics/riemann/method.hpp>` defines `numerics::riemann::Method` for selecting HLLC, HLL, Rusanov or Roe at runtime.

`krona::numerics::riemann` computes approximate inviscid Euler fluxes from two prepared states (`left` and `right`) and a face normal pointing from left to right. It does not reconstruct fields, evaluate boundary conditions, pick time steps, or assemble residuals.

```cpp
#include <krona/numerics/riemann/flux.hpp>
namespace ri = krona::numerics::riemann;
```

`flux.hpp` includes `types.hpp`, `eos.hpp`, `hll.hpp`, `hllc.hpp`, and `roe.hpp`. Include `krona/numerics/riemann/state_jacobians.hpp` separately for `physical_flux_jacobian()`.

## Contents

- [1. States, orientation, and units](#1-states-orientation-and-units)
- [2. Available solvers](#2-available-solvers)
- [3. Thermodynamic adapters](#3-thermodynamic-adapters)
- [4. One-face example](#4-one-face-example)
- [5. Results and failures](#5-results-and-failures)
- [6. Kernel use and runtime selection](#6-kernel-use-and-runtime-selection)
- [7. Ownership and asynchrony](#7-ownership-and-asynchrony)
- [8. Physical flux Jacobian](#8-physical-flux-jacobian)

## 1. States, orientation, and units

`State<R>` holds one floating-point side state (`density`, `velocity`, `pressure`, `internal_energy`, `sound_speed`). Velocity is in global mesh coordinates, and `internal_energy` is specific internal energy $e$ (excluding kinetic energy).

Call any solver as `solver(left, right, normal)`. **The normal is unit length and points from left to right** (owner → neighbor on a mesh face; checked within `128 * (eps(R) + eps(GeometryReal))`). Both states and the normal share scalar type `R`; a solver's parameter type (such as `Roe<Parameter>`) is cast to `R`.

- `conservative(state)` returns `krona::flow::Conservative<R>` with `density = ρ`, `momentum = ρu`, `total_energy_density = ρ(e + |u|²/2)`.
- `physical_flux(state, normal)` and `result.flux` return `krona::flow::Flux<R>` (flux **per unit area**):

$$
F_n = \left(\rho u_n,\ \rho u_n \mathbf{u} + p \mathbf{n},\ (\rho E + p) u_n\right), \qquad E = e + \tfrac{1}{2}|\mathbf{u}|^2.
$$

- `wave_flux(U_right - U_left, S)` returns `S * (U_right - U_left)` per unit area.

`conservative()`, `physical_flux()`, and `wave_flux()` are direct algebraic helpers with no input validation.

## 2. Available solvers

| Solver | Behavior / model requirements |
| --- | --- |
| `Rusanov{}` | Local Lax–Friedrichs: average of physical fluxes with dissipation speed `max(|u_n| + a)` across the two sides. |
| `Hll<Speeds>{}` | Two-wave HLL flux. Uses the upwind physical flux when both outer waves share a sign. |
| `Hllc<Speeds>{}` | Three-wave HLLC flux resolving the contact wave. Falls back to HLL by default if the intermediate fan or flux is unusable. |
| `Roe{gamma}` | Five-wave ideal-gas Roe flux for constant `gamma > 1` with `p = (γ - 1)ρe`. Checks `p ≈ (γ - 1)ρe` and `a² ≈ γp/ρ` within `128 * (eps(R) + eps(Parameter))`, plus intermediate density/internal-energy positivity. Entropy fix and HLL fallback are on by default. |

`Rusanov`, `Hll`, and `Hllc` never query an EOS—the caller ensures `(ρ, u, p, e, a)` are thermodynamically consistent.

HLL and HLLC default to `DavisSpeeds`:

$$
S_L = \min(u_{n,L} - a_L,\ u_{n,R} - a_R), \qquad
S_R = \max(u_{n,L} + a_L,\ u_{n,R} + a_R).
$$

To disable fallback (or entropy fix in Roe):

```cpp
auto strict_hllc = ri::Hllc<>{ri::DavisSpeeds{}, false};
auto strict_roe  = ri::Roe{1.4, true, false}; // gamma, entropy_fix, fallback
```

Fallback only handles intermediate-fan or flux failures—invalid inputs, bad outer wave bounds, and Roe model mismatches fail directly. Roe's fallback always uses HLL with `DavisSpeeds`; HLLC's uses its configured speed policy.

## 3. Thermodynamic adapters

| Adapter | What it does |
| --- | --- |
| `from_thermodynamics(q, velocity)` | Copies `density`, `pressure`, `internal_energy`, `sound_speed` from `q` and adds `velocity` (returns `State<R>` in the velocity's scalar type). No EOS call or validation. |
| `from_pT(eos, p, T, velocity)` | Calls `eos.from_pT(p, T)` and converts to `State<R>`. |
| `from_conservative(eos, U)` | Calls `flow::try_split_conservative(U, s)`, then `eos.from_rhoe(s.density, s.internal_energy)`. |
| `ideal_gas_from_rhop(gas, rho, velocity, p)` | Ideal-gas shortcut: `e = p / ((γ - 1)ρ)`, `a = sqrt(γp / ρ)`. |

`thermodynamics::IdealGas` also has specialized `from_pT` and `from_conservative` overloads that skip computing entropy/logarithms. Invalid inputs yield marker states (zeros/`NaN`s) that the solver rejects later. Generic EOS adapters follow the EOS's own error policy (which may abort before reaching the solver).

Keep the energy reference consistent between the EOS and `U`. Shifted negative `e` is allowed by general state checks, but incompatible with `Roe`.

## 4. One-face example

```cpp
krona::thermodynamics::IdealGas<double> gas;
gas.validate();

const auto left  = ri::from_pT(gas, 101325.0, 300.0, ri::Vector<double>{50.0, 0.0, 0.0});
const auto right = ri::from_pT(gas, 95000.0,  290.0, ri::Vector<double>{20.0, 0.0, 0.0});
const ri::Vector<double> normal{1.0, 0.0, 0.0};

const auto result = ri::integrated_flux(ri::Hllc<>{}, left, right, normal, 2.0);
krona::mpi::require(result.valid(), "Invalid Riemann flux");
// result.flux includes area 2.0; result.max_signal_speed stays in velocity units.
```

| Call | Geometry / returned flux |
| --- | --- |
| `solver(left, right, normal)` | Unit normal; flux **density** (no area). |
| `integrated_flux(solver, left, right, area_vector)` | Normalizes `area_vector = area * normal` and multiplies flux by `area`. |
| `integrated_flux(solver, left, right, normal, area)` | Unit normal and finite positive `area` passed separately. |

`max_signal_speed` is never multiplied by `area`. For `dU/dt = -sum(flux)/V`, subtract an owner-to-neighbor integrated flux from the owner and add it to the owned neighbor.

## 5. Results and failures

`Result<R>` holds `flux`, `max_signal_speed`, and `status`. Check `valid()` before using `flux`; `used_fallback()` reports whether HLL replaced the requested solver.

| `Status` | `valid()` | Meaning |
| --- | --- | --- |
| `Success` | `true` | Requested solver succeeded. |
| `HllFallback` | `true` | HLL fallback succeeded. |
| `InvalidState` | `false` | Nonfinite fields, nonpositive `ρ`/`p`/`a`, or nonfinite conservative state. |
| `InvalidNormal` | `false` | Nonfinite, nonunit normal or nonpositive/nonfinite area. |
| `IncompatibleModel` | `false` | State does not match Roe's ideal-gas relations for `gamma`. |
| `InvalidFan` | `false` | Bad outer wave bounds (`!(S_L < S_R)` or nonfinite), or intermediate-fan failure without fallback. |
| `NonfiniteFlux` | `false` | Nonfinite flux (including area-multiply overflow) or nonpositive/nonfinite speed. |

Solver failures return quiet `NaN`s instead of throwing.

## 6. Kernel use and runtime selection

Dispatch the runtime solver choice once on the host so each kernel runs with a concrete solver type:

```cpp
using Exec = krona::execution::ExecutionSpace;
using R = krona::ComputeReal;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

Exec exec{};
Kokkos::View<ri::Result<R>*, typename Exec::memory_space> results("riemann/results", count);

auto launch = [&](auto solver) {
    Kokkos::parallel_for("riemann/faces", Policy(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t f) {
            results(f) = ri::integrated_flux(
                solver, left_states(f), right_states(f), normals(f), static_cast<R>(areas(f)));
        });
};

enum class Method { Rusanov, Hll, Hllc, Roe };
const Method method = Method::Hllc;
switch (method) {
case Method::Rusanov: launch(ri::Rusanov{}); break;
case Method::Hll:     launch(ri::Hll<>{}); break;
case Method::Hllc:    launch(ri::Hllc<>{}); break;
case Method::Roe:     launch(ri::Roe{gas.gamma}); break;
}
exec.fence("Riemann results ready");
```

In production kernels, consume valid fluxes immediately and record error/fallback flags via `krona::diagnostics` rather than storing a `Result` array.

- **Custom speed policy** for `Hll<Speeds>` / `Hllc<Speeds>`: device-copyable callable `(State<R>, State<R>, Vector<R>) -> WaveSpeeds<R>` returning finite `left < right`.
- **Custom solver** compatible with `integrated_flux()`: callable `(left, right, normal) -> Result<R>`.

## 7. Ownership and asynchrony

Built-in states, results, and solver objects hold only scalars (no pointers, allocations, internal kernel launches, fences, or MPI). Keep captured Kokkos views alive until the surrounding kernel completes, and synchronize explicitly before host reads or cross-instance access.

## 8. Physical flux Jacobian

Include `<krona/numerics/riemann/state_jacobians.hpp>`. `physical_flux_jacobian(state, normal, eos)` returns the $5\times 5$ single-state Jacobian $A_n = \partial F_n / \partial U$ (as `math::Matrix5<R>`, **per unit face area**) for a fixed unit normal $\mathbf{n} = (n_x, n_y, n_z)$:

- Rows: flux densities `(mass, mx, my, mz, energy)`.
- Columns: conservative densities $(\rho,\ \rho u,\ \rho v,\ \rho w,\ \rho E)$.
- Internally calls `flow::primitive_from_conservative_jacobian` using `eos.rhoe_derivatives(rho, e)`. See [FLOW.md](../flow/flow.md#3-state-transformation-jacobians) for the state-transformation Jacobians $\partial W / \partial U$ and $\partial U / \partial W$.

Defining $u_n = \mathbf{u}\cdot\mathbf{n}$, $H = (\mathcal{E} + p)/\rho$, $\beta = p_e / \rho$, and $\alpha = p_\rho + \beta(\tfrac{1}{2}|\mathbf{u}|^2 - e)$ (where $p_\rho = (\partial p/\partial\rho)_e$, $p_e = (\partial p/\partial e)_\rho$):

$$
A_n = \frac{\partial F_n}{\partial U} =
\begin{bmatrix}
0 & n_x & n_y & n_z & 0 \\[4pt]
\alpha n_x - u u_n & u_n + (1 - \beta)u n_x & u n_y - \beta v n_x & u n_z - \beta w n_x & \beta n_x \\[4pt]
\alpha n_y - v u_n & v n_x - \beta u n_y & u_n + (1 - \beta)v n_y & v n_z - \beta w n_y & \beta n_y \\[4pt]
\alpha n_z - w u_n & w n_x - \beta u n_z & w n_y - \beta v n_z & u_n + (1 - \beta)w n_z & \beta n_z \\[4pt]
u_n(\alpha - H) & H n_x - \beta u u_n & H n_y - \beta v u_n & H n_z - \beta w u_n & (1 + \beta)u_n
\end{bmatrix}.
$$

For a calorically perfect gas, $\beta = \gamma - 1$ and $\alpha = (\gamma - 1)|\mathbf{u}|^2 / 2$. Multiply by face area when assembling finite-volume matrix contributions. This is the single-state physical flux Jacobian; Riemann flux linearizations supply their own left and right derivatives.
