# Lid-driven cavity (Re = 100)

Classic isothermal lid-driven cavity on $[0, 1] \times [0, 1] \times [0, 0.1]$ m with stationary no-slip bottom and side walls, a moving top lid at $\mathbf{u} = (1, 0, 0)\ \text{m/s}$, and symmetry on the front and back planes.

With $\rho = 1.0\ \text{kg/m}^3$, $\mu = 0.01\ \text{Pa}\cdot\text{s}$, $L = 1.0\ \text{m}$, and $U_{\mathrm{lid}} = 1.0\ \text{m/s}$, the Reynolds number is $\mathrm{Re} = \rho U_{\mathrm{lid}} L / \mu = 100$. Because the domain has no `PRESSURE_OUTLET`, the pressure-correction system is pure Neumann; `krona_incompressible_solver` checks global mass compatibility (`[flow.compatibility]`) and pins one pressure cell symmetrically.

The mesh uses $32 \times 32 \times 1 = 1{,}024$ hexahedra with symmetric `tanh_both` clustering (`strength = 1.5`) toward the cavity walls. Momentum convection uses `muscl_kappa` ($\kappa = 1/3$) with skew correction.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml -v
```

The final snapshot is written to `out/cavity/incompressible.h5`. Pass `--outdir <dir>` to override the output directory. Compare the vertical and horizontal centerline velocity profiles (`u_x(0.5, y)` and `u_y(x, 0.5)`) against the $\mathrm{Re} = 100$ benchmark of Ghia, Ghia & Shin (1982).
