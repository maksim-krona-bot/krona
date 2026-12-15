# Discontinuous scalar advection

A rectangular pulse moves to the right with velocity $(1,0,0)$. At time $t$ the exact solution is
one between $x=0.25+t$ and $x=0.75+t$, and zero outside that interval. The exact average in a cell
is the fraction of its extent in $x$ covered by the pulse. The leading front exits the channel
at $t=0.25$. The supplied run ends at $t=0.5$, when the trailing front is at $x=0.75$.

## Run

From `examples/transport/scalar`, generate the supplied [mesh](mesh.toml) and use
the same MPI size for partitioning and solving.

```sh
krona_mesh_generator discontinuous_advection/mesh.toml discontinuous_advection/mesh.cgns
mpirun -np 2 krona_mesh_partitioner discontinuous_advection/mesh.cgns discontinuous_advection/mesh.h5
mpirun -np 2 krona_scalar_transport discontinuous_advection/mesh.h5 \
    discontinuous_advection/transport.toml discontinuous_advection/bc.toml \
    --case discontinuous_advection --outdir=out/discontinuous_advection/quadratic_limited -v
```

The supplied [transport configuration](transport.toml) uses Barth–Jespersen limiting.
To run without the limiter, set `cell_limiter = "none"` and use
`--outdir=out/discontinuous_advection/quadratic_unlimited`. For an upwind reference, also set
`method = "first_order"` and use a separate output directory. Keep the partition, timestep and
number of steps the same for the comparison. Backward Euler gives an advective Courant
number of 0.03 on the supplied mesh.

## Read the results

The final `pulse bounds` line gives the global minimum and maximum of the computed cell averages.
`undershoot` measures how far the minimum falls below zero, and `overshoot` how far the maximum
exceeds one. `transition_volume_percent` is the percentage of the domain occupied by cells with
$0.1 < \bar\phi < 0.9$. On this channel it measures how much of the domain the two fronts span
at those thresholds. Compare the snapshot fields `phi`, `phi_exact` and `phi_error` to see the shape
of each front and any oscillations within the range $[0,1]$.
