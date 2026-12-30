# Cell gradients

`krona::numerics::gradient::GradientOperator<Exec, Coefficient, Accumulator>` computes cell-centered gradients of scalar or multicomponent fields on a fixed 3D mesh. It writes **owned cells only** and reuses one precomputed plan across fields and iterations.

| Header | Main API | Purpose |
| --- | --- | --- |
| `krona/numerics/gradient/options.hpp` | `Scheme`, `Interpolation`, `Options` | Gradient method, interpolation and pivot tolerance. |
| `krona/numerics/gradient/types.hpp` | `Requirements`, `requirements()`, `CellRange` | Mesh-data masks and owned-cell ranges. |
| `krona/numerics/gradient/gradient_operator.hpp` | `GradientOperator` | Prepared operator and async apply methods (`apply_*_async`). |
| `krona/numerics/gradient/correction.hpp` | `CellGradients`, `cell_gradients()`, `GradientCorrection`, `NoCorrection` | Reads existing gradients and projects them onto geometric vectors. |

Scheme kernels live in `gradient/detail/` (`green_gauss_cell.hpp`, `green_gauss_face.hpp`, `least_squares.hpp`, `cell_accumulator.hpp`, `validation.hpp`).

## Contents

- [1. Input and output](#1-input-and-output)
- [2. Select a scheme and prepare the mesh data](#2-select-a-scheme-and-prepare-the-mesh-data)
- [3. Complete scalar example](#3-complete-scalar-example)
- [4. Application interfaces](#4-application-interfaces)
- [5. Compute a subset of owned cells](#5-compute-a-subset-of-owned-cells)
- [6. Project gradients for explicit corrections](#6-project-gradients-for-explicit-corrections)
- [7. Precision and plan storage](#7-precision-and-plan-storage)
- [8. Asynchrony and lifetime](#8-asynchrony-and-lifetime)

## 1. Input and output

Each input component uses the extended cell layout (`required_input_size() == n_cells + n_bfaces`, where `n_bfaces = n_faces - n_inner_faces`):

```text
[ 0, n_own )       [ n_own, n_cells )     [ n_cells, n_cells + n_bfaces )
 owned cells         MPI ghost cells       physical boundary-face values
```

External face `f` reads slot `n_cells + (f - n_inner_faces)`—the actual value at the boundary face centroid, not a reflected ghost value.

**Required preparation order:** update owned values → halo-exchange MPI ghosts → fill boundary-face slots → launch the gradient operator. The operator does not exchange ghosts or evaluate boundary conditions.

Outputs need at least `n_own` entries per component. Only the requested owned interval is overwritten (no pre-initialization needed); any ghost or boundary slots stay untouched. For an input with `N` components, `apply_async()` writes `3*N` components ordered `3*c + axis`:

- Component `c` → `3*c + 0` (`∂/∂x`), `3*c + 1` (`∂/∂y`), `3*c + 2` (`∂/∂z`).
- Scalar → `[∂φ/∂x, ∂φ/∂y, ∂φ/∂z]`.
- Velocity `(u, v, w)` → `[du/dx, du/dy, du/dz, dv/dx, dv/dy, dv/dz, dw/dx, dw/dy, dw/dz]`.

All inputs and outputs in one call must share the same floating-point scalar type (inputs may be `const`; outputs must be mutable) and be accessible from `Exec` with valid pointers and positive strides. SoA and AoS layouts may be mixed. Outputs must not alias inputs or each other (not checked at runtime).

## 2. Select a scheme and prepare the mesh data

```cpp
namespace gradient = krona::numerics::gradient;
gradient::Options options{}; // Scheme::LeastSquaresFace by default.
const auto needed = gradient::requirements(options);
```

`requirements(options)` returns the required `MeshData`, `AuxConnType`, and `AuxGeomType` masks. All schemes require grouped faces and `MeshData::FaceCells | MeshData::Geometry` (with unit owner-to-neighbor normals, centroids for owned and ghost cells, and positive owned volumes for Green–Gauss).

| `Scheme` (`name()`) | Required auxiliary data | How it works |
| --- | --- | --- |
| `LeastSquaresFace` (`"LEAST_SQUARES_FACE"`) | `CellFaces` | Precomputes 3 weights per owned-cell/face incidence via weighted least squares (`double` setup). Each apply gathers sample differences across owned-cell rows. |
| `GreenGaussCell` (`"GREEN_GAUSS_CELL"`) | `CellFaces` (+ `FaceInterpolationWeights` if selected) | Each owned cell sums its incident face contributions and writes its gradient once. |
| `GreenGaussFace` (`"GREEN_GAUSS_FACE"`) | None (+ `FaceInterpolationWeights` if selected) | Clears selected owned cells, then loops over local faces and atomically adds contributions to owners/neighbors. |

`LeastSquaresFace` does not numerically use volumes, areas, or normals, though the API still requires `MeshData::Geometry`. Attaching `FaceCellDistanceVector` (`C_neigh - C_owner` for interior faces, `F - C_owner` for boundary faces) avoids recomputing displacements from centroids during setup.

### Options

| Field | Default | Meaning |
| --- | --- | --- |
| `scheme` | `LeastSquaresFace` | One of the three schemes above. |
| `interpolation` | `Arithmetic` | Interior-face value for Green–Gauss: `0.5` (`Arithmetic`) or `FaceInterpolationWeights` owner weight (`AuxiliaryWeights`). Ignored by least squares. |
| `pivot_tolerance` | `1e-12` | Relative Cholesky pivot threshold for 3D least squares. Checked finite in `(0, 1)` for **all** schemes. |

### Formulas

**Green–Gauss** (both sweeps compute the same expression; boundary values come directly from the appended slots):

$$\nabla\phi_P \approx \frac{1}{V_P}\sum_{f\in P} A_f\,\mathbf{n}_{P,f}\,(\phi_f - \phi_P), \qquad \phi_f = w\,\phi_P + (1 - w)\,\phi_N.$$

Subtracting $\phi_P$ gives zero for a constant field on every face. `GreenGaussFace` uses atomic adds, so rounding order can vary across schedules. Neither mode adds skewness correction or limiting.

**Least squares** (inverse-distance-squared weighted fit across face neighbors, including ghosts, and boundary face centroids):

$$\min_{\mathbf{g}} \sum_s \frac{(\mathbf{d}_s \cdot \mathbf{g} - (\phi_s - \phi_P))^2}{|\mathbf{d}_s|^2}.$$

Setup solves a scaled 3×3 normal system with Cholesky and aborts if a stencil is singular or ill-conditioned (no 2D fallback). The resulting weights depend only on geometry and are reused for every variable.

## 3. Complete scalar example

Computes the gradient of `phi = 2*x - 3*y + 0.75*z` using analytically filled owned, ghost, and boundary entries:

```cpp
#include <krona/numerics/gradient/gradient_operator.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/fields/field_storage.hpp>
#include <array>

namespace gradient = krona::numerics::gradient;
namespace device = krona::mesh::device;
namespace host = krona::mesh::host;
namespace fields = krona::fields;
using Exec = krona::execution::ExecutionSpace;
using Real = krona::StorageReal;

Exec exec{};
gradient::Options options{};
const auto needed = gradient::requirements(options);

const auto host_conn = host::build_aux_connectivity(host_mesh, needed.connectivity);
const auto host_geom = host::build_aux_geometry(host_mesh, needed.geometry);
device::MeshStorage<Exec> mesh{host_mesh, {.data = needed.mesh}, exec};
device::AuxConnectivityStorage<Exec> conn{host_conn, exec};
device::AuxGeometryStorage<Exec> geom{host_geom, exec};
gradient::GradientOperator<Exec> op{mesh.view(), conn.view(), geom.view(), options, exec};

const auto owned = static_cast<std::size_t>(host_mesh.n_own);
fields::FieldStorage<Real, 1, Exec> phi{"phi", op.required_input_size(), fields::FieldLocation::CellExtnd, exec};
fields::FieldStorage<Real, 3, Exec> grad_phi{"grad_phi", owned, fields::FieldLocation::OwnCell, exec};

auto initial = phi.create_host_buffer();
for (krona::LocalIndex i = 0; i < host_mesh.n_cells; ++i)
    initial(i) = 2*host_mesh.cell_centroid_x[i] - 3*host_mesh.cell_centroid_y[i]
               + Real{0.75}*host_mesh.cell_centroid_z[i];
for (krona::LocalIndex f = host_mesh.n_inner_faces; f < host_mesh.n_faces; ++f) {
    const auto i = static_cast<std::size_t>(host_mesh.n_cells)
                 + static_cast<std::size_t>(f - host_mesh.n_inner_faces);
    initial(i) = 2*host_mesh.face_centroid_x[f] - 3*host_mesh.face_centroid_y[f]
               + Real{0.75}*host_mesh.face_centroid_z[f];
}

auto observed = grad_phi.create_host_buffer();
krona::execution::complete(exec, [&] {
    Kokkos::deep_copy(exec, phi.view().kokkos_view(), initial);
    op.apply_async(phi.view().as_const(), grad_phi.view());
    Kokkos::deep_copy(exec, observed, grad_phi.view().kokkos_view());
});
// observed(i, {0,1,2}) ~= {2, -3, 0.75}
```

When a requirement mask is `None`, an empty auxiliary view is accepted. Reuse `op` whenever only field values change; rebuild it if geometry, topology, numbering, or options change.

## 4. Application interfaces

| Method | Inputs / outputs |
| --- | --- |
| `apply_async(input, output, range = {})` | `FieldView<T, N>` → mutable `FieldView<T, 3*N>` in `3*c + axis` order. |
| `apply_component_async(input, x, y, z, range = {})` | One rank-1 input view → three rank-1 output views (supports strided subviews). |
| `apply_set_async(inputs, x, y, z, range = {})` | Four `std::array<View, N>` (`N > 0`). Fuses all `N` gradients into one stencil traversal. |

```cpp
// Single component:
op.apply_component_async(phi.view().component(0),
    grad_phi.view().component(0), grad_phi.view().component(1), grad_phi.view().component(2));

// Fused batch from separate allocations or non-contiguous slots:
op.apply_set_async(std::array{q.component(0), q.component(1)},
                   std::array{g.component(0), g.component(3)},
                   std::array{g.component(1), g.component(4)},
                   std::array{g.component(2), g.component(5)});
```

In `apply_set_async`, each `std::array` holds one concrete view type, and all inputs/outputs share one scalar precision.

## 5. Compute a subset of owned cells

`gradient::CellRange{begin, end}` uses signed `LocalIndex` bounds with defaults `begin = 0`, `end = -1` (`-1` selects `n_own`; note this differs from `reconstruction::CellRange`, which uses `std::size_t`).

```cpp
const krona::LocalIndex split = host_mesh.n_own / 2;
op.apply_async(phi.view(), grad_phi.view(), {0, split});
op.apply_async(phi.view(), grad_phi.view(), {split, -1});
op.execution_space().fence("Both owned ranges ready");
```

- Requires `0 <= begin <= end <= n_own`. Empty ranges launch no kernels, though full view extents are still checked.
- Entries outside `[begin, end)` stay untouched; stencil neighbors may lie outside the range.
- `GreenGaussCell` and `LeastSquaresFace` visit only selected rows. `GreenGaussFace` scans **all** local faces on every nonempty range call, so avoid splitting it into many small ranges.

## 6. Project gradients for explicit corrections

`krona/numerics/gradient/correction.hpp` reads existing gradients and dots them with a caller-supplied vector $\mathbf{t}$ (for example, nonorthogonal diffusion or boundary tangential corrections).

```cpp
#include <krona/numerics/gradient/correction.hpp>

const auto reader = gradient::cell_gradients(grad_phi.view()); // variable 0 (use (field, c) for variable c)
reader.template validate<Exec>(owned);
const gradient::GradientCorrection correction{reader};

// Inside a kernel:
const Real delta = correction.increment(cell, tx, ty, tz);
const Real face  = correction.interior(owner, neighbour, owner_weight, tx, ty, tz);
```

- `cell_gradients(gx, gy, gz)` also accepts three rank-1 Kokkos views (possibly strided or mixed floating-point types, read in their common scalar type). `size()` returns the shortest input extent.
- `validate<Exec>(count)` checks accessibility, extent, and non-null / positive-stride descriptors on the host without fencing.
- Formulas: `increment` computes $\mathbf{t} \cdot \nabla\phi_P$; `interior` computes $\mathbf{t} \cdot [w\nabla\phi_P + (1 - w)\nabla\phi_N]$ (`owner_weight` multiplies the owner gradient; exchange ghost gradients first if `neighbour` is a ghost).
- Method calls also accept face contexts: `correction(ctx)` (reads `ctx.owner, tx, ty, tz`) and `correction.interior(ctx, tx, ty, tz)` (reads `ctx.owner, neighbour, owner_weight`).
- `NoCorrection` exposes the same interface and returns `0` without a reader.
- Common vectors (caller supplies scaling/sign/area): boundary tangential $\mathbf{t} = \mathbf{x}_f - \mathbf{x}_P - ((\mathbf{x}_f - \mathbf{x}_P)\cdot\mathbf{n})\mathbf{n}$; interior nonorthogonal $\mathbf{t} = A(\mathbf{n} - \mathbf{d}/(\mathbf{d}\cdot\mathbf{n}))$.
- `GradientCorrection` also accepts any custom device callable `gradients(cell)[axis]` (`axis` in `0, 1, 2`).
- Include `<krona/numerics/gradient/validation.hpp>` for the host checks shared by boundary and transport operators. `validate_gradients<Exec>(reader, count)` calls the reader's validation hook or checks its available `memory_space` and `size()` metadata. `validate_correction_data<Exec>(correction, count)` checks the gradient reader or custom correction. Pass the owned count for boundary faces and include ghosts when the stencil reads neighbours across ranks.

Evaluation performs no validation or clamping; the caller checks for finite inputs and outputs.

## 7. Precision and plan storage

`GradientOperator<Exec = execution::ExecutionSpace, Coefficient = GeometryReal, Accumulator = AccumulationReal>`:

| Type | Role |
| --- | --- |
| Field scalar `T` | Input/output precision deduced from each call's views. |
| `Coefficient` (default `GeometryReal`) | Storage type for precomputed least-squares weights (prepared in `double`). |
| `Accumulator` (default `AccumulationReal`) | Contribution and cell-local accumulation precision. |

In `GreenGaussFace`, each contribution is cast to `T` before the atomic add into the output array. Only `LeastSquaresFace` allocates a coefficient buffer (`"gradient/ls_coefficients"`, 3 weights per owned-cell/face incidence); `coefficient_bytes()` returns its byte span (`0` for Green–Gauss or empty plans).

Inspectors: `scheme()`, `name()`, `required_input_size()`, `coefficient_bytes()`, `execution_space()`. The operator is non-copyable and non-movable and allocates no per-call buffers.

## 8. Asynchrony and lifetime

| Operation | Behavior |
| --- | --- |
| `requirements(options)` | Host-only mask query. |
| `GradientOperator(...)` | **Blocking** local setup: validates descriptors/mesh (checks positive owned volumes for Green–Gauss), prepares least-squares weights, fences `exec`. |
| `apply_async()` / `apply_component_async()` / `apply_set_async()` | Validates on host and queues kernels on `execution_space()`. **No fence.** |
| `cell_gradients(...)` / `validate<Exec>(count)` | Host descriptor setup/checks only; no allocation, kernels, or fence. |
| `GradientCorrection` / `NoCorrection` | Inline device math inside the caller's kernel. |

No method performs MPI calls or halo exchanges. Queue producers, gradient calls, and consumers on the same `Exec` instance (or synchronize explicitly). Keep the operator, mesh/cache arrays (including host caches borrowed on `HostSpace`), and field buffers alive until all kernels finish—the destructor does **not** fence.
