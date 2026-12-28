# Nonorthogonal half-channel with free-slip top wall

Steady isothermal flow through a two-block channel $[0, 4] \times [0, 1] \times [0, 0.2]$ m whose internal interface slants from $(1.7, 0)$ to $(2.3, 1)$, producing nonorthogonal interior faces (up to $\approx 31^\circ$) while keeping the inlet, outlet, and horizontal walls aligned with the coordinate axes.

The inlet prescribes uniform velocity $\mathbf{u} = (1, 0, 0)\ \text{m/s}$, the bottom wall is no-slip (`ADIABATIC_WALL`), the top wall is free-slip (`SLIP_WALL`), and the outlet fixes gauge pressure $p = 0$. With $\rho = 1.0\ \text{kg/m}^3$, $\mu = 0.05\ \text{Pa}\cdot\text{s}$, and $H = 1.0\ \text{m}$, the Reynolds number is $\mathrm{Re} = 20$. Downstream, the velocity approaches the half-Poiseuille profile $u(y) = 1.5\,y(2 - y)\ \text{m/s}$ with $\mathrm{d}p/\mathrm{d}x = -0.15\ \text{Pa/m}$.

This case exercises the nonorthogonal and explicit viscous controls:

- `nonorthogonal_correction = true` with `nonorthogonal_correctors = 2` and `require_orthogonal = false`
- `transpose_viscous = true` (explicit $\nabla\cdot(\tau - \mu\nabla\mathbf{u})$)
- `green_gauss_cell` gradients with `auxiliary_weights` interpolation
- `SLIP_WALL` boundary condition

The mesh contains $24 \times 10 \times 1 = 240$ hexahedra.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml -v
```

The final snapshot is written to `out/skewed_channel/incompressible.h5`. Pass `--outdir <dir>` to override the output directory.
