# SIMPLE with Spalart-Allmaras

Use this C++ interface for steady RANS or transient URANS at constant density.
Link `krona::solver_incompressible` and `krona::solver_turbulence`.
The [SA-neg model](../transport/turbulence/spalart-allmaras.md) works on one cell at a time.
The solver below owns the fields and uses the [scalar solver](solver-scalar.md#5-nonlinear-updates)
to advance the working variable $\tilde\nu$.

## Set up the equation

Build [SIMPLE](solver-incompressible.md) and finalize the physical boundary manager first.
Use the same mesh, halo plan, MPI communicator and execution instance for both solvers.
Attach wall distances to the geometry before you build the SA equation.
Each owned cell needs a positive distance to the nearest no-slip wall.

```cpp
#include <krona/solvers/incompressible/solver.hpp>
#include <krona/solvers/turbulence/spalart_allmaras.hpp>
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>

namespace si = krona::solvers::incompressible;
namespace st = krona::solvers::turbulence;
namespace tr = krona::transport;
using R = krona::ComputeReal;

st::Options options;
options.scalar.time_scheme = flow.options().time_scheme;
options.scalar.time_step = flow.options().time_step;
options.scalar.outer.relaxation = 0.7;

st::SpalartAllmaras<> sa(host, mesh, connectivity, geometry, halo_plan,
    tr::UniformCoefficient<R>{mu}, options, comm, exec);
Kokkos::deep_copy(exec, sa.variable().component(0), initial_nu_tilde);

const auto patches = tr::turbulence::sa::boundary_view(flow_bc, inlet_nu_tilde, backflow_nu_tilde);
const auto coupled = si::CoupledTransport{sa, patches};
const auto result = flow.solve_steady(flow_bc, coupled);
```

Here `mu` is the **dynamic** molecular viscosity. For a spatially varying value, pass a device
reader as the fourth template argument of `SpalartAllmaras`. Keep its ghost and boundary values
current. The working variable has units of **kinematic** viscosity. It starts at zero.
Give it a positive seed for a turbulent solution. With zero initial and incoming values the
zero solution can persist. SA-neg also accepts negative values.

You only need to set the owned cells. The first solve fills the other entries using the
[SA boundary conditions](../transport/turbulence/boundary.md). For a closed domain use
`boundary_view(flow_bc)`. Keep the physical manager and the equation alive while using
`coupled`. A separate pressure projection or a body force works as in an ordinary SIMPLE call.

## One outer iteration

1. SIMPLE solves momentum with $\mu + \mu_t$ from the current field. It always includes the
   transpose and divergence terms of the viscous stress when coupled. Both parts use the same
   face viscosity. Interior faces use distance-weighted arithmetic interpolation. Boundary faces
   use their own values, so a resolved wall has zero eddy viscosity even if the first cell has a positive value.
2. SIMPLE corrects the face mass flux, velocity and pressure. It exchanges the corrected velocity,
   fills the boundary values and recomputes its gradient. SA uses this gradient for production.
   The next momentum solve reuses it.
3. The scalar solver transports $\tilde\nu$ with the corrected mass flux, including its sign at outlets.
   It computes the gradient of $\tilde\nu$ before evaluating the source and its slope.
   Density multiplies both terms. The time term uses the cell mass $\rho V$.
4. The scalar solver applies one relaxed increment and refreshes the field. SA recomputes its
   diffusion coefficient and $\mu_t$ for the next iteration, including ghosts and boundary faces.

Read the latest fields through `sa.variable()`, `sa.gradient()` and `sa.eddy_viscosity()`.
All three use `CellExtnd` order. The momentum equation sees the latest viscosity on its next solve.

## Stopping and time steps

SIMPLE sets the iteration limit. Each flow iteration adds one entry to `sa.history()` before
the flow observer runs. The entry gives the trial time, the global L2 norm of the integrated
SA residual before the update, and the linear iteration count. A solve converges when the
flow tests pass and the SA residual is at most
`max(absolute_tolerance, relative_tolerance * largest_residual_so_far)`.
The SA defaults are zero and `1e-6`, respectively. Each steady solve or time step starts a fresh history.

For URANS, set the same time scheme and step size on both solvers. Replace the steady call above with

```cpp
flow.initialize_history(flow_bc, start_time);
for (int i = 0; i < steps; ++i) {
    const auto step = flow.advance(flow_bc, coupled);
    // Check step.solve.converged before continuing.
}
```

Use the same equation object for every step. It saves the initial field on the first call to
`advance`. Both solvers start BDF2 with backward Euler and keep the accepted fields fixed
throughout the inner iterations. Each call accepts one time level, even if the iteration
limit is reached. In that case `step.solve.converged` is false.

Keep convection and diffusion enabled. Use centroid convection because SIMPLE supplies one
integrated mass flux per face. The default SA halo tags are 111 and 112. Keep them distinct
from each other and from all flow tags.
