# Scalar finite-volume solver

`krona::solvers::scalar::Solver` assembles and solves one scalar equation using convection and diffusion from `transport/scalar`, [volume sources](../transport/transport-balance.md) and the time operator in `transport/transient`. Include `<krona/solvers/scalar/solver.hpp>` and link `krona::solver_scalar` in a build with a linear algebra backend.

## Contents

- [1. Ownership and inputs](#1-ownership-and-inputs)
- [2. Providers and time integration](#2-providers-and-time-integration)
- [3. Assembly and outer updates](#3-assembly-and-outer-updates)
- [4. Execution and synchronization](#4-execution-and-synchronization)
- [5. Nonlinear updates](#5-nonlinear-updates)

## 1. Ownership and inputs

Use `<krona/solvers/scalar/options.hpp>` and `krona::solver_options` for the numerical controls alone. The default time scheme is backward Euler. The [linear solve](../linalg/linalg.md) uses FGMRES with RELAXATION. Its implicit relative tolerance follows the linear system precision, even when the field storage has a different precision.

For TOML input, link `krona::transport_scalar_config` and include `<krona/transport/scalar/config.hpp>`. Pass the returned `config.solver` to the solver. The application supplies the physical coefficients, initial field, step count and output schedule.

The solver owns the CSR matrix, RHS, linear solver, halo exchanges, gradient operator and limiter workspace, and accepted time levels. It updates two independent writable views for the scalar and its gradient. The caller can allocate each field with `FieldsManager` or a standalone `FieldStorage`. Keep both field allocations, mesh data and partition communicator alive for the life of the solver. Initialize the owned values before the first solve.

Allocate both fields at `FieldLocation::CellExtnd` with `boundary.required_field_size()` rows. Owned cells precede MPI ghosts and one slot per boundary face. The solver initializes the gradient to zero. Each solve or trial update refreshes all rows of both fields, including for upwind and quadratic convection. The last gradient becomes the starting point for the next deferred correction. The application can save [both fields](../io/solver-fields.md#application-snapshots).

Construct the solver with the host partition, matching device mesh and cell-to-face incidence, auxiliary geometry view and halo plan. Attach the metrics selected by `numerics::gradient::requirements()`. Diffusion can compute face normal distances and area-to-distance ratios from the mesh or reuse cached values. The same applies to the face interpolation weights and nonorthogonality vectors used by its correction.

The finalized scalar boundary manager or projected scalar view must use the same mesh and execution instance. Use matching halo tags across neighbour ranks and distinct tags for exchange groups that can be active simultaneously.

## 2. Providers and time integration

The caller supplies these policies. They run on the selected execution space.

| Input | Contract |
| --- | --- |
| Face flux | Returns the signed, area-integrated mass flow rate at the face. Use a prescribed velocity policy or `FaceMassFlux` for a precomputed face field. At MPI interfaces the copies must represent the same physical flux in their respective owner orientations. |
| Diffusion law | An `IsotropicDiffusion` law with a callable face coefficient provider. |
| Source | Returns source density per unit cell volume for each owned cell. The default is zero. |
| Mass | For transient runs, returns integrated cell mass $\rho V$ for each owned cell at the requested time level. |

Supply a flux and diffusion policy to the solve methods. `Options::convection` and `Options::diffusion` determine which terms enter the equation.

For a steady solve, select `numerics::time::Scheme::Steady` and call `solve_steady`. For a transient solve, initialize the history with the initial field and its mass at the physical start time. Pass that time as the second argument to `initialize_history()` when starting from a saved field. The default start time is zero. `next_time()` exposes the absolute evaluation time so that the caller can bind time-dependent providers before calling `advance`. The implicit time step is fixed. BDF2 starts with backward Euler and then uses two accepted levels. Each accepted layer stores its own mass values, so replacing the current density buffer after a step preserves the history.

```cpp
namespace ss = krona::solvers::scalar;

ss::Options options;
options.time_scheme = krona::numerics::time::Scheme::Bdf2;
options.time_step = 0.01;

ss::Solver solver(host, mesh, connectivity, geometry, halo_plan,
                  phi, grad_phi, options, comm, exec);
solver.initialize_history(initial_mass);

for (int step = 0; step < steps; ++step) {
    auto source = make_source(solver.next_time());
    const auto result = solver.advance(boundary, flux, diffusion, mass, source);
    // phi and grad_phi are current on all extended rows at result.time.
}
```

The example assumes `phi` and `grad_phi` are writable views with one and three components respectively. The caller supplies the providers and the prepared mesh and boundary objects.

## 3. Assembly and outer updates

### 1. Assemble the base system

Both `solve_steady(boundary, flux, law, source, inflow)` and `advance(boundary, flux, law, mass, source, inflow)` accept an optional final inflow policy. By default `FixedValueInflow` samples the scalar fixed value. A custom device policy can take `(context, condition)` or `(context, condition, mass_rate)` and supply the transported value for inward mass flux independently of the diffusion relation. Return a nonfinite value to flag invalid inflow data.

The solver builds the CSR pattern once. Each call to `solve_steady()` or `advance()` assembles fresh coefficients and a base RHS. It evaluates the providers and boundary profiles at time zero for a steady solve and at the new step time for a transient solve.

| Term | Matrix | Base RHS |
| --- | --- | --- |
| Time derivative | Diagonal $w_0 M^{n+1}$. | Accepted history $-\sum_{j\ge 1} w_j M^{n+1-j}\phi^{n+1-j}$. |
| Convection | Donor-cell upwind contributions, including physical outflow. | Prescribed inflow contributions. |
| Diffusion | Two-point diffusion and the implicit part of the boundary flux. | Prescribed diffusive boundary terms, with zero explicit correction. |
| Source | Zero. | Integrated source $sV$. |

Here $M=\rho V$ is the integrated cell mass and the time weights $w_j$ include the inverse step size. Each history term uses the mass stored with that accepted scalar field. Spatial assembly evaluates boundary fluxes through the boundary manager. The boundary slots supply samples to the gradient and limiter operators.

### 2. Prepare the fields and assemble the corrections

For each outer pass with explicit corrections, the solver prepares fields in this order.

1. Exchange the current scalar ghosts. Fill the scalar boundary samples.
2. Compute owned cell gradients. For quadratic reconstruction, also fit the owned polynomials. Quadratic fitting weights are built once from the mesh centroids, cell moments and face neighbours.
3. Compute active limiter factors and exchange the derivatives and factors used across MPI interfaces.

For nonorthogonal diffusion, the first boundary samples use the gradient left by the previous preparation, including across solve calls. The gradient starts at zero when the solver is constructed. When cell limiting is also active, the solver fills the boundary samples a second time with the new gradient, then computes the limiter factors. The new gradient also supplies the explicit diffusion correction.

The solver restores the base RHS and adds the convection and diffusion corrections using the prepared fields. The matrix stays fixed during the outer passes. When the active operators use only the base system, the solver skips field preparation and correction assembly.

`quadratic_degree_counts()` reports the local owned-cell counts for the constant, linear and quadratic fits.

### 3. Solve and accept

Each linear solve starts from the current owned scalar. When the RHS has no explicit corrections, the solver solves the base system once and applies the full update. With explicit corrections, the solver runs `options.outer.iterations` passes and applies `options.outer.relaxation` after each solve. It requires linear convergence for each frozen system. The full residual with corrections re-evaluated at the final field is outside that check. In particular, `options.linear.verify_residual` checks the frozen linear system.

After the final update, the solver exchanges scalar ghosts, evaluates boundary samples and recomputes the owned gradients. It exchanges gradient ghosts and evaluates the corrected face values and derivatives together. A transient solve then saves the updated owned field and its cell masses in the accepted history and advances the time. The result reports the evaluation time and one linear iteration count per solve that was performed. A steady diffusion problem with only prescribed fluxes or gradients requires the caller to provide a reference or handle the constant nullspace.

## 4. Execution and synchronization

`solve_steady()` and `advance()` are collective and blocking. Call them in the same order on every rank. Use the solver's execution instance for dependent work or finish external producers before the solver reads their inputs.

Call `solver.synchronize(boundary, law, time)` when another equation needs the initial scalar values before the first solve. This exchanges ghosts and refreshes boundary values and gradients without solving a system or advancing time. The [SA solver](solver-turbulence.md) uses it to compute the first eddy viscosity.

The solver uses one [diagnostic status](../diagnostics/diagnostics.md) for scalar boundary conditions, convection, diffusion, sources and time contributions. It checks base assembly before solving and commits native matrix and vector writes before the collective linear solve. With explicit corrections, it opens another batch on that status and checks the boundary values and corrections together after the outer loop, before accepting the step. A reported device assembly error or linear nonconvergence aborts the MPI job.

See the operator guides for [convection](../transport/scalar/transport-scalar-convection.md), [diffusion](../transport/scalar/transport-scalar-diffusion.md), and [time integration](../transport/transport-transient.md). For stencil inputs and preparation order, see [gradients](../numerics/numerics-gradient.md#1-input-and-output) and [cell limiter factors](../numerics/numerics-reconstruction.md#3-prepare-and-use-cell-factors).

## 5. Nonlinear updates

Use `iterate_steady` or `iterate_transient` when a source or a transport coefficient changes with the solution. Each call does **one** update. This lets a flow solver alternate between the flow equations and several scalar equations. Each scalar solver has its own matrix, field, history and relaxation factor.

### One update

A source provider reads the current field and returns a [source and its slope](../transport/transport-balance.md#scalar-sources-that-depend-on-the-unknown) per unit volume. The solver exchanges cell values and computes the gradients before sampling the source. You can read those gradients even with upwind convection.

```cpp
const auto result = solver.iterate_steady(boundary, flux, diffusion, source);
```

The solver rebuilds the residual $R$ and solves $A\,\delta q=R$ starting from zero increment. The matrix uses upwind convection and two-point diffusion. The residual also includes the selected higher-order fluxes and nonorthogonal correction. Face coefficients stay fixed during the linear solve. The source adds $VS$ to the residual and $-V\,dS/dq$ to the diagonal. If your provider reads a separate coefficient field, refresh it before each call.

`result.residual` measures the imbalance **before** the update. It is the square root of the sum of squared cell residuals over all ranks. Each owned cell counts once. `result.linear_iterations` tells you how much work the inner linear solve took. Use the nonlinear residual to decide whether the outer loop has converged.

The solver applies $q_\mathrm{trial}=q+\alpha\,\delta q$ with `options.outer.relaxation`, including for first-order schemes. The caller controls the number of updates. `options.outer.iterations` only controls the deferred passes in `solve_steady` and `advance`.

To set a bound, pass a device function as the next argument after `source`. Its arguments are the cell index, the old value and the relaxed trial value. It returns the value to store. A custom inflow policy can follow it. The default leaves finite values unchanged. This matters for [SA-neg](../transport/turbulence/spalart-allmaras.md), which allows a negative working variable. The solver checks for overflow, updates the ghosts and fills the boundary slots and gradients before it returns.

### Several trials at one physical time

Call `initialize_history` once with the initial mass and time. Each call to `iterate_transient` uses `next_time()` and the same accepted layers. The first BDF2 step uses backward Euler. The second accepted layer enables BDF2.

```cpp
solver.initialize_history(initial_mass, start_time);
for (std::size_t step = 0; step < steps; ++step) {
    const auto time = solver.next_time();
    for (std::size_t i = 0; i < max_updates; ++i) {
        // Refresh the inputs for this trial at the same physical time.
        const auto trial = solver.iterate_transient(boundary, flux, diffusion,
                                                     mass_at(time), source);
        if (trial.residual <= tolerance) break;
    }
    // This example accepts the last trial even if the loop reached its limit.
    solver.accept_step();
}
```

Use a positive update limit and make the same acceptance decision on every rank. `accept_step()` saves the current field with the mass sampled on the last trial. It advances the clock once. Leave the field unchanged between the last trial and acceptance. Calling `accept_step()` twice or calling `advance()` with a pending trial raises an error. A caller that needs more iterations can keep updating the same trial.
