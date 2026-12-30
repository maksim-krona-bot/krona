# Compressible flow solver

`krona::solvers::compressible::Solver` solves the five compressible equations on a static, partitioned 3D mesh. It runs Euler with inviscid fluxes by default. Set `Options::viscous_enabled` to include laminar viscous stress, viscous work, and heat conduction. The steady mode uses local pseudo-time stepping. The transient mode uses the same inner loop to solve each physical time level.

Include `<krona/solvers/compressible/solver.hpp>` and link `krona::solver_compressible` in a build with Trilinos enabled.

## Contents

- [1. Ownership and inputs](#1-ownership-and-inputs)
- [2. Models and options](#2-models-and-options)
- [3. Set up and solve](#3-set-up-and-solve)
- [4. One pseudo-time iteration](#4-one-pseudo-time-iteration)
- [5. Convergence, diagnostics, and output state](#5-convergence-diagnostics-and-output-state)
- [6. Advance a physical time step](#6-advance-a-physical-time-step)

## 1. Ownership and inputs

The solver owns the block system, the linear solver, the residual workspace, the halo exchanges and the reconstruction workspaces. The caller allocates the conservative fields, primitives and primitive gradients and passes writable packs. `fields::pack()` can combine separate allocations in the same memory space. Keep those allocations disjoint and keep them, the mesh storage, and the partition communicator alive for the life of the solver.

| Pack | Component order | Type and extent |
| --- | --- | --- |
| `ConservativePack` | `rho, rho*u, rho*v, rho*w, rho*E` | `Real`, exactly the owned cells. `E` is specific total energy. |
| `PrimitivePack` | `p, u, v, w, T` | Extended fields in owned, ghost and boundary order. |
| `GradientPack` | xyz derivatives of each primitive in pack order | 15 independent components with the same extended extent. |

`Real` controls state and flux arithmetic. `Storage` defaults to `StorageReal`. The residual workspace uses `AccumulationReal`, and the native matrix, RHS, and linear increment use `SolverReal`.

Use the host partition, its matching device mesh view, device `CellFaces` connectivity, and the mesh halo plan. Use `FieldLocation::CellExtnd` and `boundary.required_field_size()` for primitives and gradients. Attach the auxiliary metrics selected by `numerics::gradient::requirements(options.gradient)`. The solver computes gradients from the current primitives for every scheme. Quadratic reconstruction has its own cell moments, fitting weights and derivative fields.

Finalize a [physical boundary manager](../boundary/boundary-physical.md) for the same mesh, equation of state, and execution-space instance. Use matching halo tags on neighbouring ranks and distinct tags for exchanges that can run concurrently.

## 2. Models and options

Use `<krona/solvers/compressible/options.hpp>` and `krona::solver_options` to construct numerical controls independently of the backend. An empty `Options::time` selects steady flow. The linear defaults are FGMRES with RELAXATION, 500 iterations and a restart length of 50.

To read TOML, link `krona::transport_compressible_config` and include `<krona/transport/compressible/config.hpp>`. The returned `config.solver` contains the numerical controls, including bulk viscosity. The application builds the molecular transport models from `config.molecular` of type `transport::properties::MolecularOptions`.

Use a device-copyable calorically perfect EOS, such as `thermodynamics::IdealGas<Real>`. The solver uses checked acoustic conversions from `(p,T)` and `(rho,e)`, derivatives in `(rho,e)`, and constant `cv()`. Here `e` is specific internal energy. The boundary model must use the same thermodynamic parameters.

Pass a device-copyable molecular property model. In viscous mode its `evaluate<Real>(state)` supplies dynamic viscosity and thermal conductivity. For example, combine a constant or Sutherland viscosity with constant conductivity or a constant Prandtl number. Set bulk viscosity separately with `Options::bulk_viscosity`. See the [property models](../transport/transport-properties.md).

| Option | Effect |
| --- | --- |
| `flux` | Selects HLLC, HLL, Rusanov or Roe for the Euler residual. Roe requires a calorically perfect EOS with a public `gamma` member and `p = (gamma - 1)*rho*e`. |
| `reconstruction` | Selects first order, linear, MUSCL kappa, TVD or quadratic. Higher-order traces can use the Barth–Jespersen cell limiter. TVD also has its own slope-ratio limiter. |
| `quadrature` | `numerics::face_quadrature::Scheme::Centroid` (default) or `Gauss` for integration of the inviscid residual. Gauss preparation uses the host face vertices and geometry. |
| `gradient` | Sets the cell gradient method and its geometry requirements. |
| `time` | Optional `TimeOptions{scheme, dt}` for a fixed-step transient run. |
| `pseudo_time` | Sets the CFL, update relaxation, residual tolerances, and maximum number of updates. |
| `linear` | Sets the [linear solver](../linalg/linalg.md), preconditioner, and stopping controls for the correction equation. |

## 3. Set up and solve

This example uses a viscous ideal gas with constant transport coefficients. It assumes a prepared mesh, finalized boundary manager configured with the same gas, and writable fields sized as above. `Exec` is the execution space of `exec` and `Real` is the chosen arithmetic type.

```cpp
#include <krona/flow/primitive.hpp>
#include <krona/flow/initial_state.hpp>
#include <krona/solvers/compressible/solver.hpp>
#include <krona/transport/properties/properties.hpp>

namespace cs = krona::solvers::compressible;
namespace tp = krona::transport::properties;

// In the caller's setup code
const krona::thermodynamics::IdealGas<Real> gas{};
gas.validate();
auto properties = tp::TransportProperties{
    tp::ConstantViscosity{static_cast<Real>(1.8e-5)},
    tp::ConstantConductivity{static_cast<Real>(0.025)}};

cs::Options options;
options.viscous_enabled = true;
options.linear.preconditioner = "RELAXATION";

using Solver = cs::Solver<Exec, Real, decltype(properties)>;
const auto conserved = krona::fields::pack(density.view(), momentum.view(), energy.view());
const auto primitives = krona::fields::pack(pressure.view(), velocity.view(), temperature.view());
const auto gradients = krona::fields::pack(grad_p.view(), grad_u.view(), grad_t.view());

krona::flow::initialize_from_primitive(exec, conserved, primitives, gas, KOKKOS_LAMBDA(std::size_t) {
    return krona::flow::Primitive<Real, true>{Real{100000}, {Real{0}, Real{0}, Real{0}}, Real{300}};
});
Solver solver(host, mesh, connectivity, geometry, halo_plan,
              conserved, primitives, gradients, gas, properties, options, comm, exec);
const auto result = solver.solve_steady(boundary);
```

`initialize_from_primitive()` uses a device-callable sampler indexed by owned cell to fill both state packs with the same physical state. A caller supplying both packs directly must initialize them consistently before solving. Call initialization and solve methods in the same order on all ranks. Use the same execution instance for dependent work or finish external producers before the solver reads their fields.

## 4. One pseudo-time iteration

1. **Prepare cell fields.** Exchange primitive ghosts and fill the boundary samples, then compute the cell gradients. In viscous mode, use the first gradient to correct the boundary samples, then recompute the gradient once. For quadratic convection, fit the owned gradients and Hessians from the primitive cell fields.
2. **Prepare the face reconstruction.** Select the inner and boundary traces, compute any limiter factors and exchange the active derivatives and factors. Bind the two traces to one Euler reconstruction. Each trace uses the prepared factors if its scheme reconstructs an increment. The viscous operator uses the unlimited standalone gradients.
3. **Evaluate the residual.** Accumulate the signed Euler, viscous and physical time contributions, convert them to the linear RHS and measure its norm. On boundary faces, quadratic uses its fitted polynomial, linear and MUSCL extrapolate a linear trace, and TVD uses the owner-cell value. The boundary manager supplies the exterior state.
4. **Update when needed.** Assemble the compact Jacobian and add the time diagonals. The Euler inner blocks use cell-centred frozen Rusanov. The boundary blocks use the boundary reconstruction from the residual, evaluated at the centroid. Symmetry faces and slip walls with zero normal wall velocity use the analytic reflected Rusanov derivative for an ideal gas. Other Euler boundary faces use finite differences. Both hold the reconstruction increment fixed. The viscous blocks use frozen transport coefficients and the default wall linearization. Solve from a zero increment, apply the relaxed conservative correction and recover the owned primitive variables.

The solver owns one [diagnostic status](../diagnostics/diagnostics.md) for physical boundary preparation, Euler fluxes, viscous fluxes and time contributions. During field preparation, it checks each batch of boundary samples before using them for gradients or limiter bounds. It opens a new batch on the same status before assembling the residual and checks it after assembly, before the linear solve. An iteration that skips the Jacobian still checks its residual.

The physical-face slots supply samples for gradients and the limiter. The flux operators evaluate physical boundary conditions through the boundary manager. Boundary profiles use physical time zero throughout the steady solve.

With Gauss quadrature, the solver prepares the inviscid face rule once. It evaluates residual traces and cell limiter checks at the quadrature points. The boundary Jacobian still uses the centroid interior trace with the same limiter factors as the residual. MPI exchanges the shared factor field together with the reconstruction derivatives.

For cell volume $V_i$ and pseudo-step $\Delta\tau_i$, the linear system is

$$
(J + D)\,\delta U = R,
\qquad D_i = \frac{V_i}{\Delta\tau_i} I_5,
\qquad U_i^{k+1} = U_i^k + \omega\,\delta U_i.
$$

Here $\omega$ is the configured relaxation. The residual is integrated over the cell, so the diagonal uses $V_i/\Delta\tau_i$. The implementation computes this ratio directly as $\sum_{f\in i} A_f a_{if}/\mathrm{CFL}$. Here $A_f$ is the face area and $a_{if}$ includes the cell-centred acoustic scale $|\mathbf u_i\cdot\mathbf n_f|+c_i$. In viscous mode it also includes $2\nu_i/h_f$, where $h_f$ is the centre separation projected onto the face normal, or the centre-to-face normal distance at a physical boundary. The diffusivity estimate is

$$
\nu_i = \max\left(
  \frac{4\mu_i/3+\zeta_i}{\rho_i},
  \frac{\lambda_i}{\rho_i c_v}
\right).
$$

## 5. Convergence, diagnostics, and output state

`iterate(boundary)` always performs one update. Its residual report belongs to the input state. The owned conservative and primitive fields hold the updated state on return. Primitive values and gradients are current on owned cells, MPI ghosts and boundary faces. The application writes [primitive snapshots](../io/solver-fields.md#application-snapshots) with optional gradients.

`solve_steady(boundary)` evaluates the residual before deciding whether to update. It stops when the combined residual norm satisfies

$$
\lVert R_k\rVert_2 \le
\max(\mathrm{absolute\ tolerance},
     \mathrm{relative\ tolerance}\,\lVert R_0\rVert_2)
$$

or when the update limit is reached. Its final evaluation skips the Jacobian and linear solve. `SolveResult` reports the convergence flag, the number of updates, and the initial and final norms. Reaching the update limit returns the latest state with `converged == false` if the tolerance was unmet. Linear nonconvergence, invalid assembly data, and nonphysical state updates abort the MPI job. Any primitive ghosts and boundary samples prepared during the final evaluation describe the returned state.

The five reported equation norms are global Euclidean norms of the stored linear RHS entries, in conservative component order. They are computed after conversion to `SolverReal`, with sums of squares accumulated in double precision and reduced across MPI ranks. The combined norm is the Euclidean norm over all five components. It uses the raw integrated residuals in the chosen units. The same norm is passed to the zero-guess linear solve.

The overload `solve_steady(boundary, observe)` calls the host callback on every rank with the zero-based evaluation index and an `IterationResult`. Use the callback for diagnostics. Keep any collective calls in the callback matched across ranks. For evaluations that update the state, the callback runs after the update, and its residual still describes the input iterate. The final report has an empty `linear_iterations` value. Euler reconstruction and Riemann fallback counters are local to each rank.

Enable `Options::measure_iteration_time` for per-rank phase timings in seconds. They cover field preparation, residual, Jacobian, linear solve, and state update. Field preparation includes limiter work and the exchange of derivatives and factors. Total time excludes the callback. The app reduces each duration by maximum across ranks and prints milliseconds.

See [the Euler operator](../transport/transport-euler.md) and [the viscous operator](../transport/transport-viscous.md) for their residual and linearization contracts. For the trace inputs and how the solver's limiter factors are computed, see [reconstruction](../numerics/numerics-reconstruction.md#3-prepare-and-use-cell-factors).

## 6. Advance a physical time step

Set `options.time = cs::TimeOptions{krona::numerics::time::Scheme::Bdf2, dt}` before constructing the solver. After initializing the two owned state packs, call `solver.initialize_history(initial_time)` once and then call `solver.advance(boundary)` for each physical step. The caller chooses the number
of steps. The result reports the accepted time, the scheme used, and the convergence report of the inner solve.

Backward Euler stores one accepted conservative layer. BDF2 stores two and starts with Backward Euler when only one layer is available. In each inner iteration the boundary samples, Euler and viscous residuals, and boundary Jacobian use the same new physical time. The trial conservative state changes during the inner solve, while the accepted layers are fixed.

With weights $w_j$ from the selected derivative and $U^*$ the current guess at the new time, the correction equation is

$$
\left[J + \left(\frac{V}{\Delta\tau} + w_0 V\right)I_5\right]\delta U
=
R(U^*,t^{n+1}) - V\left(w_0U^* + \sum_{j\ge 1}w_jU^{n+1-j}\right).
$$

The transient operator adds the physical residual and assembles the combined diagonal using the local pseudo-time coefficient. The final norm measures the equation on the new time level. It excludes the pseudo-time regularization. Reaching the pseudo-time update limit accepts the last valid iterate and reports `converged == false`. A detected invalid state, nonfinite residual or failed linear solve still aborts the calculation. Temporal-order studies require the inner algebraic error to be small relative to the time-discretization error.
