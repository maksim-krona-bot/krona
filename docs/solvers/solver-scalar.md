# Scalar finite-volume solver

`krona::solvers::scalar::Solver` assembles and solves one scalar equation using convection and diffusion from `transport/scalar`, [volume sources](../transport/transport-balance.md) and the time operator in `transport/transient`. Include `<krona/solvers/scalar/solver.hpp>` and link `krona::solver_scalar` in a build with Trilinos enabled.

## Contents

- [1. Ownership and inputs](#1-ownership-and-inputs)
- [2. Providers and time integration](#2-providers-and-time-integration)
- [3. Assembly and outer updates](#3-assembly-and-outer-updates)
- [4. Execution and synchronization](#4-execution-and-synchronization)

## 1. Ownership and inputs

The solver owns the CSR matrix, RHS, linear solver, halo exchanges, gradient operator and limiter workspace, and accepted time levels. It updates two independent writable views for the scalar and its gradient. The caller can allocate each field with `FieldsManager` or a standalone `FieldStorage`. Keep both field allocations, mesh data and partition communicator alive for the life of the solver. Initialize the owned values before the first solve.

Allocate both fields at `FieldLocation::CellExtnd` with `boundary.required_field_size()` rows. Owned cells precede MPI ghosts and one slot per boundary face. The solver initializes the gradient to zero. Each solve or accepted step refreshes all rows of both fields, including for upwind and quadratic convection. The last gradient becomes the starting point for the next deferred correction. The application can save [both fields](../io/solver-fields.md#application-snapshots).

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

For a steady solve, select `TimeScheme::Steady` and call `solve_steady`. For a transient solve, initialize the history with the initial field and its mass at the physical start time. Pass that time as the second argument to `initialize_history()` when starting from a saved field. The default start time is zero. `next_time()` exposes the absolute evaluation time so that the caller can bind time-dependent providers before calling `advance`. The implicit time step is fixed. BDF2 starts with backward Euler and then uses two accepted levels. Each accepted layer stores its own mass values, so replacing the current density buffer after a step preserves the history.

```cpp
namespace ss = krona::solvers::scalar;
namespace ts = krona::transport::scalar;

ss::Options options;
options.time_scheme = ts::TimeScheme::Bdf2;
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

The solver uses one [diagnostic status](../diagnostics/diagnostics.md) for scalar boundary conditions, convection, diffusion, sources and time contributions. It checks base assembly before solving and commits native matrix and vector writes before the collective linear solve. With explicit corrections, it opens another batch on that status and checks the boundary values and corrections together after the outer loop, before accepting the step. A reported device assembly error or linear nonconvergence aborts the MPI job.

See the operator guides for [convection](../transport/scalar/transport-scalar-convection.md), [diffusion](../transport/scalar/transport-scalar-diffusion.md), and [time integration](../transport/transport-transient.md). For stencil inputs and preparation order, see [gradients](../numerics/numerics-gradient.md#1-input-and-output) and [cell limiter factors](../numerics/numerics-reconstruction.md#3-prepare-and-use-cell-factors).