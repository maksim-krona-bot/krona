# Mach 3 flow over a forward-facing step

A uniform Mach 3 flow fills the tunnel at startup. The step generates a shock and the upper wall reflects it. The case solves the inviscid Euler equations with constant boundary conditions, using a dimensional setup based on the Woodward–Colella forward-facing step geometry.

The three conforming blocks contain 36,288 hexahedra. The tunnel is 3 m long and 1 m high. The step starts 0.6 m from the inlet and is 0.2 m high. A single cell in the extrusion direction and symmetry on both extrusion planes give a quasi-two-dimensional calculation.

## Run

Run from this directory with the KRONA executables on your PATH.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh-2.h5
mpirun -np 2 krona_compressible_solver mesh-2.h5 flow.toml bc.toml -v
```

The default run takes 300 steps of 10 microseconds, using Backward Euler at startup and BDF2 thereafter. It writes every 20 steps to `out/results/`, including
the final state. Use a fresh directory with `--outdir` for repeat runs. For a short check, set `steps = 12` and `every = 4` in a copy of `flow.toml`.

Compute density as `pressure / (287.05 * temperature)` using the gas constant in `flow.toml`. Plot the result on a cut through the middle of the extrusion to see the incident and reflected shocks. For comparison against another solver, use the same mesh, physical time step and output times. Compare shock positions and wall pressure along the tunnel. This example uses the usual slip wall at the step corner and the configured extrapolation at the outlet.
