# Supersonic viscous flow over a ramp

The ramp turns the incoming flow and the no-slip wall develops a boundary layer.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks for partitioning and solving.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_compressible_solver mesh.h5 flow.toml bc.toml --outdir snapshots -v
```

The final field snapshot is `snapshots/navier_stokes.h5`. Use a fresh output directory for repeat runs.
Plot pressure and velocity through the extrusion midplane. To try TVD reconstruction, run with `flow_tvd.toml` and use a separate output directory.
