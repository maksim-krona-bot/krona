# Discontinuous scalar advection

A rectangular pulse moves to the right with velocity $(1,0,0)$. At time $t$ the exact solution is one between $x=0.25+t$ and $x=0.75+t$, and zero outside that interval. The exact average in a cell is the fraction of its extent in $x$ covered by the pulse. The leading front exits the channel at $t=0.25$. The supplied run ends at $t=0.5$, when the trailing front is at $x=0.75$.

## Run

Run from this directory with the KRONA executables on your PATH. The scripts require Python 3.11 or later, NumPy and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_scalar_transport mesh.h5 transport.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/discontinuous_advection/quadratic/step_1600.h5 -o exact.h5
python3 case.py check mesh.h5 out/discontinuous_advection/quadratic/step_1600.h5 -o comparison.h5
```

The solver writes `phi`. The exact snapshot contains `phi_exact`, and the optional comparison snapshot contains `phi`, `phi_exact` and `phi_error`. The check prints volume-weighted RMS and maximum absolute error at the saved physical time. Use `exact --time` to evaluate the reference at a specified time. After remeshing or repartitioning, generate a new initial snapshot on that mesh and use fresh output paths for the generated snapshots and the solver.

The supplied [transport configuration](transport.toml) uses Barth–Jespersen limiting. To run without the limiter, set `cell_limiter = "none"` and use `--outdir=out/discontinuous_advection/quadratic_unlimited`. For an upwind reference, also set `method = "first_order"` and use a separate output directory. Keep the partition, timestep and number of steps the same for the comparison. Backward Euler gives an advective Courant number of 0.03 on the supplied mesh.

## Read the results

`case.py check` reports the global minimum and maximum of the computed cell averages. `undershoot` measures how far the minimum falls below zero, and `overshoot` how far the maximum exceeds one. `transition_volume_percent` is the percentage of the domain occupied by cells with $0.1 < \bar\phi < 0.9$. On this channel it measures how much of the domain the two fronts span at those thresholds. Use `comparison.h5` to examine each front and any oscillations within the range $[0,1]$.
