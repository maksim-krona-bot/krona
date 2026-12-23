# Advection and diffusion of a Gaussian pulse

The source is zero, the fluid moves at constant speed $u=0.8$ along $x$, and the initial pulse is uniform across the channel cross section. Its peak is one, its centre is $x_0=1.25$, and its initial standard deviation is $\sigma_0=0.12$. With $\alpha=\Gamma/\rho$, the one-dimensional constant-coefficient equation and initial data are

$$
\partial_t\phi+u\,\partial_x\phi=\alpha\,\partial_{xx}\phi,\qquad
\phi(x,0)=\exp\!\left[-\frac{(x-x_0)^2}{2\sigma_0^2}\right].
$$

## Derive the analytical reference

Use the moving coordinate $\xi=x-x_0-ut$ and write
$\phi(x,t)=g(\xi,t)$. By the chain rule,

$$
\partial_t\phi=\partial_t g-u\,\partial_\xi g,\qquad
\partial_x\phi=\partial_\xi g,\qquad
\partial_{xx}\phi=\partial_{\xi\xi}g.
$$

The terms proportional to $u$ cancel, leaving
$\partial_t g=\alpha\,\partial_{\xi\xi}g$. Try a Gaussian with
time-dependent amplitude $a(t)$ and variance $v(t)$:

$$
g(\xi,t)=a(t)\exp\!\left[-\frac{\xi^2}{2v(t)}\right],
\qquad a(0)=1,\quad v(0)=\sigma_0^2.
$$

Differentiating and dividing the heat equation by $g$ gives

$$
\frac{a'}{a}+\frac{\xi^2}{2v^2}v'
=\alpha\left(-\frac{1}{v}+\frac{\xi^2}{v^2}\right).
$$

Match the constant and $\xi^2$ terms. This gives $v'=2\alpha$ and
$a'/a=-\alpha/v$. Consequently $v=\sigma_0^2+2\alpha t$ and
$a\sqrt{v}=\sigma_0$. Returning to $x$ gives

$$
\boxed{\phi(x,t)=
\frac{\sigma_0}{\sqrt{\sigma_0^2+2\alpha t}}
\exp\!\left[-\frac{(x-x_0-ut)^2}{2(\sigma_0^2+2\alpha t)}\right].}
$$

Convection moves the centre to $x_0+ut$. Diffusion increases the variance, and the amplitude decreases so the integral over the whole line stays constant. [case.py](case.py) evaluates this expression at each cell centroid.

## Boundary conditions in the numerical run

The derived formula is exact on the infinite line. The numerical mesh covers $0\le x\le5$, with `FIXED_VALUE = 0` at the inlet and zero normal diffusive gradient at the outlet. The side walls have zero normal gradient and exactly zero convective mass flux. The longitudinal Gaussian satisfies the side-wall conditions. At the end faces the Gaussian value or gradient is only approximately zero. The supplied domain and run time keep those tails negligible for this comparison.

The [transport configuration](transport.toml) uses $\rho=1$, $\Gamma=0.002$, and 50 steps of $\Delta t=0.01$. At $t=0.5$ the reference centre is $1.65$ and its standard deviation is about $0.128$. The numerical run uses BDF2 after one Backward Euler startup step and TVD reconstruction with Van Leer limiting.

## Run

Run from this directory with the KRONA executables on your PATH. The scripts require Python 3.11 or later, NumPy and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_scalar_transport mesh.h5 transport.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/gaussian/vtk/step_50.h5 -o exact.h5
python3 case.py check mesh.h5 out/gaussian/vtk/step_50.h5 -o comparison.h5
```

The solver writes `phi`. The exact snapshot contains `phi_exact`, and the optional comparison snapshot contains `phi`, `phi_exact` and `phi_error`. The check prints volume-weighted RMS and maximum absolute error at the saved physical time. Use `exact --time` to evaluate the reference at a specified time. After remeshing or repartitioning, generate a new initial snapshot on that mesh and use fresh output paths for the generated snapshots and the solver.

[mesh.toml](mesh.toml) defines a uniform $200\times4\times4$ hexahedral mesh.
