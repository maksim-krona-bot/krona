# Diffusion of a sine mode

The fluid is at rest, the source is zero, and $\rho$ and $\Gamma$ are constant. The channel is $[0,L]\times[0,0.1]\times[0,0.1]$ with $L=1$. The initial field varies only along $x$, and the side walls have zero normal gradient. A solution depending only on $x$ satisfies the side-wall conditions automatically.

## Analytical solution

Divide the transport equation by $\rho$ and set $\alpha=\Gamma/\rho$. The problem along the channel is

$$
\partial_t\phi=\alpha\,\partial_{xx}\phi,\qquad
\phi(0,t)=\phi(L,t)=0,\qquad
\phi(x,0)=\sin\!\left(\frac{\pi x}{L}\right).
$$

Both end faces use zero Dirichlet data. The inlet reads this value from [inlet.csv](inlet.csv), which is constant over the patch.

The initial sine is an eigenfunction of the second derivative. Its second derivative is the same sine multiplied by $-(\pi/L)^2$. Seek a solution of the form $\phi(x,t)=a(t)\sin(\pi x/L)$. Substitution into the heat equation gives

$$
a'(t)=-\alpha\left(\frac{\pi}{L}\right)^2a(t),\qquad a(0)=1.
$$

Solving this ODE gives the exact solution for the channel:

$$
\boxed{\phi(x,t)=\sin\!\left(\frac{\pi x}{L}\right)
             \exp\!\left[-\alpha\left(\frac{\pi}{L}\right)^2 t\right].}
$$

The shape stays fixed and the amplitude decays exponentially. [case.py](case.py) evaluates the solution at each cell centroid for $L=1$. The supplied [transport configuration](transport.toml) uses $\rho=1$, $\Gamma=0.05$, and 100 steps of $\Delta t=0.01$, so the comparison is at $t=1$. BDF2 starts with one
Backward Euler step.

## Run

Run from this directory with the KRONA executables on your PATH. The scripts require Python 3.11 or later, NumPy and h5py. Use the same number of MPI ranks to partition the mesh and run the solver.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
python3 case.py initial mesh.h5 -o initial.h5
mpirun -np 2 krona_scalar_transport mesh.h5 transport.toml bc.toml -v
python3 case.py exact mesh.h5 --snapshot out/diffusion/vtk/step_100.h5 -o exact.h5
python3 case.py check mesh.h5 out/diffusion/vtk/step_100.h5 -o comparison.h5
```

The solver writes `phi`. The exact snapshot contains `phi_exact`, and the optional comparison snapshot contains `phi`, `phi_exact` and `phi_error`. The check prints volume-weighted RMS and maximum absolute error at the saved physical time. Use `exact --time` to evaluate the reference at a specified time. After remeshing or repartitioning, generate a new initial snapshot on that mesh and use fresh output paths for the generated snapshots and the solver.

[mesh.toml](mesh.toml) defines a uniform $40\times4\times4$ hexahedral mesh. The inlet CSV path resolves from this directory.
