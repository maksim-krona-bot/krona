# Transverse scalar advection

The velocity is $(1,0,0)$. The scalar is the smooth axial pulse from
[smooth advection](../smooth_advection/README.md) multiplied by $1+0.8\cos(8\pi y)$.
The exact solution shifts the pulse in $x$ and keeps the same transverse profile.
The flux on an $x$ face varies in $y$. The application initializes and compares exact
cell averages by integrating the two factors separately.

## Compare the integration rules

From `examples/transport/scalar`, reuse the partitioned mesh and boundary conditions from
the smooth advection example. Use the same MPI size as when partitioning the mesh.

```sh
mpirun -np 2 krona_scalar_transport smooth_advection/mesh.h5 \
    transverse_advection/transport.toml smooth_advection/bc.toml \
    --case transverse_advection --outdir=out/transverse_advection/gauss -v
```

Repeat with `quadrature = "centroid"` in `[scalars.phi.numerics.convection]` and
`--outdir=out/transverse_advection/centroid`. Keep the quadratic fit and time scheme the same.
Compare the final RMS error at $t=0.125$ as the mesh and timestep are refined.

| Cells | `dt` | `steps` |
| --- | ---: | ---: |
| `[24, 6, 6]` | 0.00125 | 100 |
| `[48, 12, 12]` | 0.0003125 | 400 |
| `[96, 24, 24]` | 0.000078125 | 1600 |

The supplied [transport configuration](transport.toml) uses unlimited reconstruction to isolate the quadrature error.
The final HDF5 snapshots contain `phi`, `phi_exact` and `phi_error`.
