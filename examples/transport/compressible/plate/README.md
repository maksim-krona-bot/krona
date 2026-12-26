# Supersonic viscous flow over a flat plate

A symmetry boundary precedes the plate. The no-slip portion starts at the leading edge.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks for partitioning and solving.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_compressible_solver mesh.h5 flow.toml bc.toml --outdir snapshots -v
```

The final field snapshot is `snapshots/navier_stokes.h5`. Use a fresh output directory for repeat runs.
Plot velocity profiles normal to the plate at several downstream positions to follow the boundary-layer development.
