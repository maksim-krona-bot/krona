# Scalar diffusion

`krona::transport::scalar::diffusion` implements finite-volume isotropic diffusion for one scalar on a static 3D mesh. It provides additive matrix assembly, a matrix-free residual, an explicit nonorthogonal correction, and a global conservation diagnostic.

Link `krona::transport_scalar_diffusion` (or `krona::transport_scalar`). Link `krona::linalg` explicitly when using KRONA matrices or linear solvers. To add a volumetric source to the same RHS or residual, see [volume sources and face fluxes](../transport-balance.md).

## Contents

- [1. Discretization and signs](#1-discretization-and-signs)
- [2. Objects and ownership](#2-objects-and-ownership)
- [3. Quick start](#3-quick-start)
- [4. Assemble or evaluate matrix-free](#4-assemble-or-evaluate-matrix-free)
- [5. Coefficients and boundary conditions](#5-coefficients-and-boundary-conditions)
- [6. Nonorthogonal correction](#6-nonorthogonal-correction)
- [7. Split inner faces for halo overlap](#7-split-inner-faces-for-halo-overlap)
- [8. Balance, completion, and diagnostics](#8-balance-completion-and-diagnostics)

## 1. Discretization and signs

The steady equation is

$$-\nabla\cdot(\Gamma\nabla\phi) = s, \qquad q_n = -\Gamma\nabla\phi\cdot\mathbf n.$$

Here `s` is a source **per unit volume** and `q_n` is an outward flux **per unit face area**. Equations are assembled in integrated form ($r = b - A\phi$):

$$r_i = s_i V_i - \sum_f Q_{i,f}^{\mathrm{out}}.$$

Face areas and cell volumes are included once; neither assembly nor the residual divides by cell volume.

For an uncorrected inner face between owner `O` and neighbour `N` with unit normal from `O` to `N`:

$$h = (\mathbf x_N - \mathbf x_O)\cdot\mathbf n > 0, \qquad a_f = \frac{\Gamma_f A_f}{h}, \qquad Q_{O\to N} = a_f(\phi_O - \phi_N).$$

Each owned row gets `+a_f` on its diagonal and `-a_f` in the neighbour column. A ghost neighbour contributes only to the column/input; its own row is assembled on its owning rank.

## 2. Objects and ownership

| Object | Role |
| --- | --- |
| `DiffusionPlan<Exec, Real>` | Validates and borrows mesh geometry, owned `CellFaces`, optional metric caches, communicator, and execution instance. |
| `DiffusionOperator<Exec, Real>` | Stores a copy of the plan and submits assembly, residual, correction, or balance kernels. |
| `DiffusionOptions` | Geometry check settings: `require_orthogonal = true`, `orthogonality_tolerance = 1e-6` (in `[0, 1)`). |
| `BalanceResult` | Global `source_integral`, `outward_boundary_flux`, and `defect = outward_boundary_flux - source_integral`. |
| `transport::assembly::SystemView` / `MatrixView` | Writable rank-1 coefficient/RHS slices and matching face entry map. |
| `scalar::AssemblyStatus<Exec>` | Checks both scalar and [balance](../transport-balance.md) diagnostics. |

Plans and operators allocate no field, graph, matrix, or face-work buffers. Keep the mesh, auxiliary connectivity/geometry caches, communicator, and all borrowed views alive until queued work completes. `Real` sets arithmetic precision; output views control storage precision.

## 3. Quick start

MPI and Kokkos must be active, and `host` must be a prepared mesh partition with grouped faces.

```cpp
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>

using namespace krona;
namespace ts = transport::scalar;
namespace td = transport::scalar::diffusion;
namespace bc = boundary::scalar;
namespace grad = numerics::gradient;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;

Exec exec{};
const auto comm = mpi::CommView::world();
mesh::device::MeshStorage<Exec> device_mesh(
    host, {.data = mesh::device::MeshData::FiniteVolume}, exec);
const auto m = device_mesh.view();
const auto host_conn = mesh::host::build_aux_connectivity(
    host, mesh::AuxConnType::CellFaces);
mesh::device::AuxConnectivityStorage<Exec> conn(host_conn, exec);

td::DiffusionPlan<Exec, Real> plan(m, conn.view(), {}, comm, exec);
td::DiffusionOperator<Exec, Real> diffusion(plan);
ts::AssemblyStatus<Exec> status(exec);

boundary::BoundaryLayout<Exec, Real> layout(host, m, exec);
bc::Manager<Exec, Real> boundary(layout);
for (const auto& patch : layout.catalog().patches())
    boundary.set(patch.range.patch_id, bc::FixedValue<Real>{300});
if (layout.catalog().needs_unlabelled())
    boundary.set_unlabelled(bc::NormalGradient<Real>{0});
boundary.finalize();

const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{2}};
```

Plan requirements:

- Grouped faces, `FaceCells`, `FaceGeometry`, `CellGeometry` (including ghost cell centres and positive owned volumes), and complete owned `CellFaces`.
- The boundary manager must borrow the same mesh arrays as the plan.
- Pass `{}` for the auxiliary geometry view to compute metrics on demand, or attach any subset of `FaceNormalDistance`, `FaceAreaOverNormalDistance`, `FaceInterpolationWeights`, and `FaceNonOrthogonalityVector`. Attached caches are checked against primary geometry on construction.
- When `require_orthogonal = true`, tangential length must not exceed `orthogonality_tolerance * h` on inner and boundary faces. Setting `require_orthogonal = false` allows skewed meshes but **does not enable a correction**.
- Rebuild the plan after geometry or numbering changes.

## 4. Assemble or evaluate matrix-free

### Assemble into CSR or BSR

`make_system_view()` supports `linalg::CsrMatrix` (row and column zero) and any equation-variable pair of `linalg::BsrMatrix`. The single-component overload selects the same row and column. The matrix must share `assembly.pattern()`, and the RHS must share the matrix's distribution.

```cpp
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/transport/assembly/adapter.hpp>

fields::FieldStorage<StorageReal, 1, Exec> phi(
    "phi", static_cast<std::size_t>(m.sizes.n_cells), fields::FieldLocation::Cell, exec);
phi.fill_async(exec, StorageReal{300});
linalg::FaceAssemblyPlan<Exec> assembly(host, comm, exec);
linalg::CsrMatrix<SolverReal, Exec> matrix(assembly.pattern());
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution());
const auto target = transport::assembly::make_system_view(matrix, rhs, assembly, exec);
Kokkos::deep_copy(exec, target.values, SolverReal{0});
Kokkos::deep_copy(exec, target.rhs, SolverReal{0});

status.begin_async();
diffusion.add_system_async(target, boundary, status, law);
const auto report = status.check();
matrix.commit();
rhs.commit();

// Check whether any rank has a Dirichlet/Robin boundary anchoring the field.
const bool local_anchor = ts::has_local_diffusion_anchor(report);
const bool global_anchor = mpi::allreduce<mpi::Reduction::logical_or>(comm, local_anchor);

linalg::Vector<SolverReal, Exec> x(matrix.distribution());
x.copy_from_component_async(phi.view().component(0), exec);
x.commit();
linalg::SolverOptions options;
options.relative_tolerance = 1e-6;
options.maximum_iterations = 500;
linalg::Solver<decltype(matrix)> linear(matrix, options);
const auto solved = linear.solve(rhs, x);
if (solved.converged) {
    x.copy_to_component_async(phi.view().component(0), exec);
    x.commit();
}
```

All contributions are additive: zero `target.values` and `target.rhs` once before the batch. Pure steady diffusion with only gradient/flux conditions is singular unless you anchor it (e.g. via a Dirichlet/Robin patch or nullspace handling).

For a BSR block system, pass `component`:

```cpp
#include <krona/linalg/bsr_matrix.hpp>

linalg::BsrMatrix<SolverReal, Exec> blocks(assembly.pattern(), 3);
linalg::Vector<SolverReal, Exec> block_rhs(blocks.distribution());
Kokkos::deep_copy(exec, blocks.overwrite_blocks(exec), SolverReal{0});
Kokkos::deep_copy(exec, block_rhs.overwrite(exec), SolverReal{0});
const auto equation = transport::assembly::make_system_view(blocks, block_rhs, assembly, exec, 1);

status.begin_async();
diffusion.add_system_async(equation, boundary, status, law);
(void)status.check();
blocks.commit();
block_rhs.commit();
```

For a coupling between two variables, select the equation and variable separately.

```cpp
const auto cross = transport::assembly::make_system_view(blocks, block_rhs, assembly, exec, 1, 2);
const auto jacobian = transport::assembly::make_matrix_view(blocks, assembly, exec, 1, 2);
```

Both views select `blocks(entry, 1, 2)` for every graph entry. Only `cross` exposes an RHS, at `cell * block_size + 1`. Each index must lie in `[0, block_size)`. The slice selects storage. The caller supplies the law, sign and boundary conditions for that term and avoids adding an RHS twice.

Without Trilinos, build `transport::assembly::SystemView{values, rhs, entries}` (or `transport::assembly::MatrixView{values, entries}`) directly from writable rank-1 Kokkos views. `rhs` must have extent `n_own`, and `entries` must supply `diagonal` (`n_own`), `owner_entries` (`n_inner_faces`), and `neighbour_entries` (`n_internal_faces`).

### Matrix-free residual

```cpp
Kokkos::View<Real*, Space> q("q", static_cast<std::size_t>(host.n_cells));
Kokkos::View<Real*, Space> residual("r", static_cast<std::size_t>(host.n_own));
Kokkos::deep_copy(exec, q, Real{300});   // Owned + current MPI ghosts.
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
diffusion.add_residual_async(q, residual, boundary, status, law);
(void)status.check();
```

`add_residual_async()` adds `b_boundary - A_diff * q` (plus explicit correction terms if supplied). Input, gradient/coefficient buffers, and output **must not overlap** (runtime checks only catch equal starting pointers).

To assemble a defect-correction equation around an iterate `phi_iterate`, use the matrix-only helpers (`add_jacobian_async`, `add_inner_jacobian_async`, `add_boundary_jacobian_async`) together with the residual:

```cpp
diffusion.add_jacobian_async(target, boundary, status, law, correction, time);
diffusion.add_residual_async(phi_iterate, target.rhs, boundary, status, law, correction, time);
```

## 5. Coefficients and boundary conditions

Pass `transport::IsotropicDiffusion{provider}`. Even though the standalone law allows zero conductivity, **this operator requires finite, strictly positive coefficients** and positive, representable transmissibilities on every processed face. Coefficients are sampled per launch and frozen during assembly.

| Coefficient provider | Requirements |
| --- | --- |
| `UniformCoefficient<Real>{gamma}` | Constant face coefficient (default `1`). |
| `FaceCoefficient{values}` | Rank-1 view covering `n_faces` (local face ID order). |
| `InterpolatedCellCoefficient{values}` | Rank-1 view covering `n_cells` (including ghosts). Harmonic mean by default (or `ArithmeticCoefficient`). Requires geometric face weight in `[0, 1]`. Uses the owner value on boundaries. |
| `OwnerCellCoefficient{values}` | Exterior-only (`n_inner_faces == 0`). Covers `n_own`. |
| Custom callable | Device-callable `operator()(const Context&) const` compiling for both `InteriorFaceContext` (has `owner_weight`) and `boundary::FaceContext` (no `neighbour`). |

A custom provider can implement `template<class Exec, class Space> void validate(const mesh::device::MeshView<Space>& mesh) const`. Assembly invokes this host hook before launching a kernel. For a composite coefficient, call `krona::transport::validate_face_coefficient<Exec>(mesh, child)` on each nested provider. Providers without a hook remain responsible for their own storage.

Example spatially varying coefficient (define at namespace scope):

```cpp
struct SpatialCoefficient {
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const
    { return Real{2} + Real{0.1} * Kokkos::sin(c.x); }
};
const auto spatial_law = transport::IsotropicDiffusion{SpatialCoefficient{}};
```

Boundary contributions use the scalar manager's affine normal-gradient relation directly — no separate boundary-field fill is required for assembly:

- `FixedValue`, `NormalGradient`, `FixedFlux`, profiles, and custom conditions are supported (see [BOUNDARY-SCALAR.md](../../boundary/boundary-scalar.md)).
- `FixedFlux` is outward flux density (positive leaves the domain); the assembler multiplies by area and converts with the same face coefficient.
- Every relation must yield finite affine flux coefficients with a nonnegative owner slope.
- Custom conditions must return `bc::Relation<Real>` from `(boundary::FaceContext<Real>, Real increment)` and be registered in `bc::Manager<Exec, Real, Custom...>`.

See [TRANSPORT-PROPERTIES.md](../transport-properties.md) for property models and coefficient interpolation rules.

## 6. Nonorthogonal correction

1. Create the plan with `DiffusionOptions{false, 1e-6}`.
2. Supply current cell gradients for owned **and real ghost** cells.

```cpp
// gx, gy, gz are ready rank-1 views covering n_cells (including ghosts).
const auto correction = grad::GradientCorrection{grad::cell_gradients(gx, gy, gz)};

status.begin_async();
diffusion.add_system_async(target, boundary, status, law, correction);
// Or: diffusion.add_residual_async(q, residual, boundary, status, law, correction);
(void)status.check();
matrix.commit();
rhs.commit();
```

For inner faces, with $\mathbf d = \mathbf x_N - \mathbf x_O$ and $h = \mathbf d\cdot\mathbf n$:

$$\mathbf T_f = A_f\left(\mathbf n - \mathbf d\,\frac{\mathbf n\cdot\mathbf n}{h}\right), \qquad \mathbf g_f = w\mathbf g_O + (1-w)\mathbf g_N, \qquad Q_{O\to N} = a_f(\phi_O - \phi_N) - \Gamma_f\,\mathbf T_f\cdot\mathbf g_f.$$

The correction is explicit: inner matrices and built-in boundary matrices stay unchanged. On physical boundaries, the same provider supplies the tangential increment `(x_f - x_O - h * n) · g_O` to the boundary relation.

To keep the base matrix fixed across outer iterations, save the uncorrected `base_rhs`, restore it each pass, and call `add_correction_async()`:

```cpp
const auto b = Kokkos::subview(rhs.overwrite(exec), Kokkos::ALL(), 0);
Kokkos::deep_copy(exec, b, base_rhs);
status.begin_async();
diffusion.add_correction_async(b, boundary, status, law, correction);
(void)status.check();
rhs.commit();
```

`add_correction_async()` verifies that custom boundary matrix slopes do not depend on the correction. Rebuild the base system if coefficients change.

`grad::cell_gradients(gx, gy, gz)` borrows rank-1 views (strided and mixed-precision allowed); `grad::cell_gradients(field, component)` reads the `3 * component + {0, 1, 2}` layout. Custom gradient providers may expose `validate<Exec>(count)` or `memory_space`/`size()` metadata. Custom corrections implement `interior(context, tx, ty, tz)` and `operator()(boundary_context)`.

A device kernel that already computed `InteriorMetrics<Real>` can pass it to `interior_flux(metrics, law, correction, flags)`. Prepare the nonorthogonal vector with `stencil.interior<Real, true>(face, time)` when using a correction. This overload and the stencil-based overload use the same coefficient and diagnostic checks.

## 7. Split inner faces for halo overlap

Replace full calls with `add_inner_*_async()` and `add_boundary_*_async()` to overlap halo exchange with interior work. A `transport::FaceRange{begin, end}` is half-open:

| Range | Faces |
| --- | --- |
| `[0, n_internal_faces)` | Owned–owned faces |
| `[n_internal_faces, n_inner_faces)` | Owned–ghost faces |

`{}` selects all inner faces, `end = -1` extends to `n_inner_faces`, and `begin == end` is a no-op.

```cpp
const auto sizes = plan.mesh_view().sizes;
const auto b = Kokkos::subview(rhs.overwrite(exec), Kokkos::ALL(), 0);
Kokkos::deep_copy(exec, b, base_rhs);
status.begin_async();
gradient_halo.start();
diffusion.add_inner_correction_async(b, status, {0, sizes.n_internal_faces}, law, correction, time);
diffusion.add_boundary_correction_async(b, boundary, status, law, correction, time);
gradient_halo.finish_async();
diffusion.add_inner_correction_async(
    b, status, {sizes.n_internal_faces, sizes.n_inner_faces}, law, correction, time);
(void)status.check();
rhs.commit();
```

Use disjoint inner ranges and call the boundary helper once per contribution. Both inner launches scan cell-to-face lists and filter by face ID before reading the neighbour.

## 8. Balance, completion, and diagnostics

`balance(field, boundary, law, source[, correction], time)` is a blocking collective diagnostic that returns global `source_integral`, `outward_boundary_flux`, and `defect = outward_boundary_flux - source_integral`. It integrates boundary fluxes and `source(cell) * volume(cell)` directly without assembling an RHS.

| Operation | Completion / communication |
| --- | --- |
| `DiffusionPlan(...)` | Blocking local geometry validation; no MPI collective. |
| `FaceAssemblyPlan(...)` | Blocking collective graph and entry-map construction. |
| `make_system_view()` | Opens native read-write access; may sync host/device. Does not commit. |
| `status.begin_async()` | Queues diagnostic reset; does not clear equation arrays. |
| `add_*_async()` methods | Queue local kernels on the plan's execution instance. |
| `status.check()` | Copies flags, fences the execution instance, and aborts via `mpi::require` on error. |
| Matrix/vector `commit()` | Closes native access after checking diagnostics; no MPI collective. |
| `balance()` | Blocking reductions plus one `MPI_Allreduce`. |

Wrap contributions in one `begin_async()` → `add_*_async()` → `check()` batch on the same execution instance. Device diagnostics reject nonfinite or nonpositive coefficients/conductances, invalid boundary fluxes, invalid corrections (including correction-dependent slopes in `add_correction_async`), and overflowing updates. Failed batches are not rolled back. `Status` destruction waits for pending work but does not replace `check()`.
