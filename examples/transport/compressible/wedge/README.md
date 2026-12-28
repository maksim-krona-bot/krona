# Mach 3 inviscid flow past a wedge

The inviscid flow forms an oblique shock where the lower wall turns into the wedge.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks for partitioning and solving.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_compressible_solver mesh.h5 flow.toml bc.toml --outdir snapshots -v
```

The final field snapshot is `snapshots/euler.h5`. Use a fresh output directory for repeat runs.
Plot pressure in the extrusion midplane to see the shock. Use `scripts/mesh_converters` to convert the snapshot. For density, divide pressure by the product of temperature and the specific gas constant from `flow.toml`.
