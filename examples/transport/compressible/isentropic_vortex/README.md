# 2D isentropic Euler vortex

Smooth analytical verification benchmark for the transient inviscid compressible solver (Shu/Yee vortex). A vortex of strength $\beta = 5$ starts at $(x_0, y_0) = (5, 5)\ \text{m}$ inside $[0, 12] \times [0, 12] \times [0, 0.25]\ \text{m}$ and convects diagonally at $(U_\infty, V_\infty) = (0.5 a_\infty, 0.5 a_\infty)$ with ambient state $p_\infty = 100{,}000\ \text{Pa}$, $T_\infty = 300\ \text{K}$, $\gamma = 1.4$, and $R = 287.05\ \text{J/(kg}\cdot\text{K)}$.

At the final time $t_{\mathrm{end}} = 2 / U_\infty \approx 0.0115201\ \text{s}$, the vortex core reaches $(7, 7)\ \text{m}$, leaving the `FAR_FIELD` boundaries essentially undisturbed.

## Analytical solution

With $r^2 = (x - x_0 - U_\infty t)^2 + (y - y_0 - V_\infty t)^2$, the exact solution satisfies

$$
\frac{u - U_\infty}{a_\infty} = -\frac{\beta}{2\pi\sqrt{\gamma}}\,e^{(1 - r^2)/2}(y - y_c), \qquad
\frac{v - V_\infty}{a_\infty} = +\frac{\beta}{2\pi\sqrt{\gamma}}\,e^{(1 - r^2)/2}(x - x_c),
$$

$$
\frac{T}{T_\infty} = 1 - \frac{(\gamma - 1)\beta^2}{8\gamma\pi^2}\,e^{1 - r^2}, \qquad
\frac{p}{p_\infty} = \left(\frac{T}{T_\infty}\right)^{\gamma/(\gamma - 1)}, \qquad
\frac{\rho}{\rho_\infty} = \left(\frac{T}{T_\infty}\right)^{1/(\gamma - 1)}.
$$

The factor $1/\sqrt{\gamma}$ in the velocity perturbation follows directly from the radial momentum balance $\partial_r p = \rho u_\theta^2 / r$.

## Run

Run from this directory with the KRONA executables on your `PATH`. The helper script requires Python 3.11 or later, NumPy, and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_compressible_solver mesh.h5 flow.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/isentropic_vortex/euler.h5 -o exact.h5
python3 case.py check mesh.h5 out/isentropic_vortex/euler.h5
```

After remeshing or repartitioning, regenerate `initial.h5` on the new mesh.

## Measure spatial convergence

Refine `cells = [N, N, 1]` and `dt = 0.011520108529149649 / N` (`steps = N`) together using `BDF2`:

| Grid | `steps` | `dt` (s) | `hllc` + `muscl_kappa(1/3)` (`rho_RMS`, order) |
| --- | ---: | ---: | ---: |
| `24 × 24 × 1` | `24` | `4.8000452204790204e-4` | `1.011e-02` (`—`) |
| `48 × 48 × 1` | `48` | `2.4000226102395102e-4` | `1.909e-03` (`2.40`) |
| `96 × 96 × 1` | `96` | `1.2000113051197551e-4` | `3.307e-04` (`2.53`) |
