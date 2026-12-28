# Transient flow over a backward-facing step

Isothermal startup flow over a backward-facing step with step height $h = 1.0\ \text{m}$, inlet channel height $H_{\mathrm{in}} = 1.0\ \text{m}$ ($x \in [-2, 0]$, $y \in [1, 2]$), and downstream channel height $H = 2.0\ \text{m}$ ($x \in [0, 6]$, $y \in [0, 2]$), extruded to $z \in [0, 0.1]\ \text{m}$.

With $\rho = 1.0\ \text{kg/m}^3$, uniform inlet speed $U = 1.0\ \text{m/s}$, and $\mu = 0.02\ \text{Pa}\cdot\text{s}$, the step-height Reynolds number is $\mathrm{Re}_h = \rho U h / \mu = 50$ ($\mathrm{Re}_{2h} = 100$). The solver advances with `bdf2` (using `backward_euler` on the first step) for `120` physical steps of $\Delta t = 0.1\ \text{s}$ ($t_{\mathrm{end}} = 12.0\ \text{s}$), with Choi/Majumdar transient Rhie-Chow history lag enabled and `linear` momentum reconstruction limited by `barth_jespersen`.

The three conforming graded blocks contain $320 + 960 + 960 = 2{,}240$ hexahedra, clustered toward the horizontal walls (`tanh_both`) and the step corner (`geometric`). The outlet enables `DIRECTION_TEMPERATURE` backflow (without a `temperature` key, since the run is isothermal) in case transient startup reverses flow near the exit.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml -v
```

Snapshots are written every `20` steps (`step_20.h5`, ..., `step_120.h5`) to `out/backward_step/`. Pass `--outdir <dir>` to override the output directory. For a short smoke check, reduce `flow.time.steps` and `flow.output.every` in a copy of `flow.toml`.
