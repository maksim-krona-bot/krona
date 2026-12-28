# Steady laminar Poiseuille channel flow

Isothermal, constant-density fluid flows through a straight channel $[0, 4] \times [0, 1] \times [0, 0.2]$ m with no-slip top and bottom walls and symmetry on the extrusion planes. The inlet prescribes a parabolic velocity profile from [inlet_ux.csv](inlet_ux.csv) with centerline speed $u_{\max} = 1.5\ \text{m/s}$ (mean speed $\bar u = 1.0\ \text{m/s}$), and the outlet fixes gauge pressure $p = 0$.

With $\rho = 1.0\ \text{kg/m}^3$, $\mu = 0.05\ \text{Pa}\cdot\text{s}$, and channel height $H = 1.0\ \text{m}$, the Reynolds number is $\mathrm{Re} = \rho \bar u H / \mu = 20$. The mesh has $40 \times 20 \times 1 = 800$ uniform hexahedra.

## Analytical solution

The fully developed profile and linear pressure drop satisfy

$$
u(y) = 4 u_{\max} \frac{y(H - y)}{H^2} = 6 y(1 - y)\ \text{m/s}, \qquad
\frac{\mathrm{d}p}{\mathrm{d}x} = -\frac{8 \mu u_{\max}}{H^2} = -0.6\ \text{Pa/m},
$$

so $p(x) = 0.6\,(4 - x)\ \text{Pa}$ with $p(0) = 2.4\ \text{Pa}$ at the inlet and $p(4) = 0\ \text{Pa}$ at the outlet. The CSV table samples $y$ at steps of $0.025\ \text{m}$, hitting every inlet face centroid exactly.

## Run

Run from this directory with the KRONA executables on your PATH. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml -v
```

Snapshots are written to `out/poiseuille/incompressible.h5`. Pass `--outdir <dir>` to override the output directory. The inlet CSV path resolves from the working directory on rank zero.
