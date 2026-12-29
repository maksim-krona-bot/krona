# Nonorthogonal diffusion of a sine mode

Pure diffusion of the same one-dimensional eigenmode as [diffusion](../diffusion/README.md),

$$
\phi(x, t) = \sin(\pi x)\exp\!\left[-\alpha \pi^2 t\right], \qquad \alpha = \frac{\Gamma}{\rho} = 0.05,
$$

on a two-block domain $[0, 1] \times [0, 1] \times [0, 0.1]$ whose internal interface slants from $(0.425, 0)$ to $(0.575, 1)$ ($\approx 8.53^\circ$). Both end faces fix $\phi = 0$, and the top, bottom, front, and back walls apply zero normal gradient.

This case isolates the cross-diffusion term required on nonorthogonal meshes:

- With `nonorthogonal_correction = false`, the spatial error stalls at order zero as the mesh is refined.
- With `nonorthogonal_correction = true` and `iterations = 4`, full second-order convergence is recovered across `least_squares_face` and `green_gauss_cell` gradients.

## Run

Run from this directory with the KRONA executables on your `PATH`. The scripts require Python 3.11 or later, NumPy, and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_scalar_transport mesh.h5 transport.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/nonorthogonal_diffusion/scalar.h5 -o exact.h5
python3 case.py check mesh.h5 out/nonorthogonal_diffusion/scalar.h5 -o comparison.h5
```

To compare against the uncorrected discretization, set `nonorthogonal_correction = false` and `outer_iteration.iterations = 1` in a copy of `transport.toml` (keeping `require_orthogonal = false`), and pass a separate `--outdir`.

## Mesh refinement reference (`t = 1.0`, `dt = 0.005`, `200` steps)

| Cells (total) | `nonorthogonal_correction = false` (`RMS`, order) | `nonorthogonal_correction = true` (`RMS`, order) |
| --- | ---: | ---: |
| `24 × 10 × 1` | `4.913e-03` (`—`) | `3.582e-04` (`—`) |
| `48 × 20 × 1` | `5.106e-03` (`-0.06`) | `9.068e-05` (`1.98`) |
| `96 × 40 × 1` | `5.157e-03` (`-0.01`) | `2.377e-05` (`1.93`) |
