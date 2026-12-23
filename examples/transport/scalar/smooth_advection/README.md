# Smooth scalar advection

The velocity is $(1,0,0)$. A compact pulse moves along the channel without diffusion or a source. With $s = (x-1/4-t)/(1/2)$, the exact solution is $\sin^4(\pi s)$ for $0 < s < 1$ and zero elsewhere. The pulse stays away from the inlet and outlet through the final time $t=0.125$.

[case.py](case.py) initializes **cell averages** and evaluates the exact averages at the requested time. For the supplied axis-aligned hexahedra, it integrates the pulse along the cell's interval in $x$. Side faces have zero normal flux. On the end faces of a cell, the solution is uniform in $y$ and $z$, so the centre value is also the face average.

## Run

Run from this directory with the KRONA executables on your PATH. The scripts require Python 3.11 or later, NumPy and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_scalar_transport mesh.h5 transport.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/smooth_advection/vtk/step_100.h5 -o exact.h5
python3 case.py check mesh.h5 out/smooth_advection/vtk/step_100.h5 -o comparison.h5
```

The solver writes `phi`. The exact snapshot contains `phi_exact`, and the optional comparison snapshot contains `phi`, `phi_exact` and `phi_error`. The check prints volume-weighted RMS and maximum absolute error at the saved physical time. Use `exact --time` to evaluate the reference at a specified time. After remeshing or repartitioning, generate a new initial snapshot on that mesh and use fresh output paths for the generated snapshots and the solver.

The solver prints global counts for the three stencil degrees. The supplied [transport configuration](transport.toml) uses quadratic reconstruction without a cell limiter.

## Measure spatial convergence

Use the same final time and refine the mesh and timestep together.

| Cells | `dt` | `steps` |
| --- | ---: | ---: |
| `[24, 6, 6]` | 0.00125 | 100 |
| `[48, 12, 12]` | 0.0003125 | 400 |
| `[96, 24, 24]` | 0.000078125 | 1600 |

Regenerate and repartition the mesh, then regenerate the initial snapshot after changing the cell counts. Compute the observed order as $\log_2(E_h/E_{h/2})$ using the reported RMS errors. To check that the timestep is small enough, halve it again at a fixed mesh and double the number of steps. Use the degree counts to spot fallbacks that can affect the spatial error. To compare with `linear`, also set `numerics.gradient.method` to `least_squares_face`.
