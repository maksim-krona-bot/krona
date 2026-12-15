# Smooth scalar advection

The velocity is $(1,0,0)$. A compact pulse moves along the channel without diffusion or a source. With
$s = (x-1/4-t)/(1/2)$, the exact solution is $\sin^4(\pi s)$ for $0 < s < 1$ and zero elsewhere.
The pulse stays away from the inlet and outlet through the final time $t=0.125$.

The application initializes **cell averages** and compares them with the exact averages at the final time.
For the supplied axis-aligned hexahedra, it integrates the pulse along the cell's interval in $x$.
Side faces have zero normal flux. On the end faces of a cell, the solution is uniform in $y$ and $z$,
so the centre value is also the face average.

## Run

From `examples/transport/scalar`, with the KRONA executables on your `PATH`:

```sh
krona_mesh_generator smooth_advection/mesh.toml smooth_advection/mesh.cgns
mpirun -np 2 krona_mesh_partitioner smooth_advection/mesh.cgns smooth_advection/mesh.h5
mpirun -np 2 krona_scalar_transport smooth_advection/mesh.h5 smooth_advection/transport.toml \
    smooth_advection/bc.toml --case smooth_advection -v
```

The solver prints global counts for the three stencil degrees and the final volume-weighted RMS and
maximum absolute errors. The HDF5 snapshots contain `phi`, `phi_exact` and `phi_error`.
The supplied [transport configuration](transport.toml) uses quadratic reconstruction without a
cell limiter and writes snapshots to `out/smooth_advection/vtk`.

## Measure spatial convergence

Use the same final time and refine the mesh and timestep together.

| Cells | `dt` | `steps` |
| --- | ---: | ---: |
| `[24, 6, 6]` | 0.00125 | 100 |
| `[48, 12, 12]` | 0.0003125 | 400 |
| `[96, 24, 24]` | 0.000078125 | 1600 |

Regenerate and repartition the mesh after changing the cell counts. Compute the observed order as
$\log_2(E_h/E_{h/2})$ using the reported RMS errors. To check that the timestep is small enough,
halve it again at a fixed mesh and double the number of steps. Use the degree counts to spot
fallbacks that can affect the spatial error. To compare with `linear`, also set
`numerics.gradient.method` to `least_squares_face`.
