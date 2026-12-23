# Transverse scalar advection

The velocity is $(1,0,0)$. The scalar is the smooth axial pulse from [smooth advection](../smooth_advection/README.md) multiplied by $1+0.8\cos(8\pi y)$.
The exact solution shifts the pulse in $x$ and keeps the same transverse profile. The flux on an $x$ face varies in $y$. [case.py](case.py) evaluates exact cell averages by integrating the two factors separately.

## Run

Run from this directory with the KRONA executables on your PATH. The scripts require Python 3.11 or later, NumPy and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_scalar_transport mesh.h5 transport.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/transverse_advection/gauss/step_100.h5 -o exact.h5
python3 case.py check mesh.h5 out/transverse_advection/gauss/step_100.h5 -o comparison.h5
```

The solver writes `phi`. The exact snapshot contains `phi_exact`, and the optional comparison snapshot contains `phi`, `phi_exact` and `phi_error`. The check prints volume-weighted RMS and maximum absolute error at the saved physical time. Use `exact --time` to evaluate the reference at a specified time. After remeshing or repartitioning, generate a new initial snapshot on that mesh and use fresh output paths for the generated snapshots and the solver.

## Compare the integration rules

Repeat with `quadrature = "centroid"` in `[scalars.phi.numerics.convection]` and `--outdir=out/transverse_advection/centroid`. Keep the quadratic fit and time scheme the same. Compare the final RMS error at $t=0.125$ with `case.py check` as the mesh and timestep are refined.

| Cells | `dt` | `steps` |
| --- | ---: | ---: |
| `[24, 6, 6]` | 0.00125 | 100 |
| `[48, 12, 12]` | 0.0003125 | 400 |
| `[96, 24, 24]` | 0.000078125 | 1600 |

The supplied [transport configuration](transport.toml) uses unlimited reconstruction to isolate the quadrature error.
