# Heated 3D square duct

Steady laminar flow with one-way coupled constant-$c_p$ energy transport in a three-dimensional square duct $[0, 1] \times [0, 0.1] \times [0, 0.1]$ m. Fluid enters uniformly at $\mathbf{u} = (0.5, 0, 0)\ \text{m/s}$ and $T = 300\ \text{K}$. The bottom wall is isothermal at $350\ \text{K}$, the top wall receives a constant inward heat flux of $500\ \text{W/m}^2$ (`flux = -500.0` because positive flux leaves the fluid), and the side walls are adiabatic.

With $\rho = 1.0\ \text{kg/m}^3$, $\mu = 0.001\ \text{Pa}\cdot\text{s}$, $c_p = 1000\ \text{J/(kg}\cdot\text{K)}$, $k = 1.0\ \text{W/(m}\cdot\text{K)}$, and hydraulic diameter $D_h = 0.1\ \text{m}$, the flow has $\mathrm{Re} = 50$ and $\mathrm{Pr} = 1.0$. The energy equation uses `tvd` (`van_leer`) convection reconstruction with skew correction, `3` deferred outer updates, and its own `[flow.linear_solver.temperature]` settings.

The mesh contains $40 \times 12 \times 12 = 5{,}760$ hexahedra with `tanh_both` clustering (`strength = 1.5`) toward the duct walls.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml -v
```

Snapshots containing `pressure`, `velocity`, and `temperature` are written to `out/heated_duct/incompressible.h5`. Pass `--outdir <dir>` to override the output directory.
