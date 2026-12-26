# Heat conduction between parallel walls

The initially stationary gas exchanges heat with walls held at 300 K and 320 K.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks for partitioning and solving.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_compressible_solver mesh.h5 flow.toml bc.toml --outdir snapshots -v
```

The final field snapshot is `snapshots/navier_stokes.h5`. Use a fresh output directory for repeat runs. Compare the steady temperature along a wall-normal line with a linear profile from 300 K to 320 K.
