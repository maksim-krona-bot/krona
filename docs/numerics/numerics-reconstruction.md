# Reconstruction

`<krona/numerics/reconstruction/options.hpp>` defines `numerics::reconstruction::Options` and the shared `Method`, `CellLimiter` and `RatioLimiter` selections. `Method::FirstOrder` disables reconstruction. Scalar and incompressible transport support the Venkatakrishnan limiter. Compressible flow accepts only `None` and `BarthJespersen`.

`krona::numerics::reconstruction` estimates field values at a point (usually a face) starting from a cell value and adding a correction. On an inner face, the owner and neighbor cells each produce a trace (`left` and `right`). On a physical boundary face, reconstruction produces the interior trace from the adjacent cell.

```text
cell values ──> derivatives (grad / Hessian) ──> optional cell limiter factors
                                                         │
                                                         ▼
                                    FaceTraces (inner left/right, boundary) ──> flux operator
```

| Include | CMake target | What it provides |
| --- | --- | --- |
| `krona/numerics/reconstruction/reconstruction.hpp` | `krona::reconstruction` | Formulas, `gradient_pack`, `gradients`, `evaluate_*`, `FaceTraces`, limiters, `compute_limiters_async`, `Quick`. |
| `krona/numerics/reconstruction/mesh.hpp` | `krona::reconstruction_mesh` | `StencilData`, `CellSides`, `PointSides`, `LineSides`, `MeshCellStencil`. |
| `krona/numerics/reconstruction/quadratic.hpp` | `krona::reconstruction` | `QuadraticPlan`, `QuadraticCoefficients`, `compute_quadratic_coefficients_async` (also include `quadratic/host/mesh_stencil.hpp` on the host). |

## Contents

- [1. Formulas and their inputs](#1-formulas-and-their-inputs)
- [2. Evaluate a face](#2-evaluate-a-face)
- [3. Prepare and use cell factors](#3-prepare-and-use-cell-factors)
- [4. Fit a quadratic](#4-fit-a-quadratic)
- [5. Prepare QUICK weights](#5-prepare-quick-weights)
- [6. Supply your own stencils](#6-supply-your-own-stencils)

## 1. Formulas and their inputs

Pass cell values as a `fields::pack(...)`—one scalar or several variables (e.g. Euler primitives `p, u, v, w, T`). All inputs share local cell indexing and follow the value pack's component order.

| Formula | Additive correction from base cell | Side descriptor |
| --- | --- | --- |
| `FirstOrder{}` | `0` | `CellSide` |
| `Linear{gradients}` | `dot(g, offset)` | `PointSide` |
| `MusclKappa{gradients, kappa, skew}` | Blended derivative + jump along line, plus skew (default `kappa = 1/3`; `1/2` gives point-valued QUICK on uniform grids) | `LineSide` |
| `Tvd{gradients, limiter, ratio, skew}` | Slope-ratio-limited jump along line, plus scaled skew (defaults: `tvd::VanLeer`, `DarwishMoukalled`, `LinearSkewCorrection`) | `LineSide` |
| `Quadratic{gradients, hessians, moments}` | Mean-preserving linear + quadratic Taylor term | `PointSide` |
| `Quick{}` | Weighted differences from upstream and downstream samples | `ThreePointStencil` |

**Gradient adapters** (non-owning, zero-copy):

- `gradient_pack(g)` — adapts a `3*N` interleaved field ordered `3*c + axis` (for 2 variables: `qx, qy, qz, Tx, Ty, Tz`).
- `gradients(gx, gy, gz)` — combines three separate axis packs in variable order.

### Line schemes (`MusclKappa` and `Tvd`)

Let $g$ be the **base cell's gradient** (not averaged with the neighbor), $d$ the vector from base centroid to opposite sample, $s$ the vector from base centroid to the evaluation point, $t \in [0, 1]$ the position along $d$, and $J = q_{\text{other}} - q_{\text{base}}$.

- **Skew term:** `LinearSkewCorrection` (default) adds $g \cdot (s - t d)$ to shift from the line onto the evaluation point. `NoSkewCorrection` returns `0`.
- **`MusclKappa`:** $t[(1-\kappa)(g \cdot d) + \kappa J] + \text{skew}$.
- **`Tvd`:** $t\psi(r)J + \min(1, \psi(r))\text{skew}$, with `DarwishMoukalled` ratio $r = 2(g \cdot d)/J - 1$. If $J = 0$, only the unscaled skew term is returned.

Available slope limiters in `krona::numerics::reconstruction::tvd`:

| Limiter | Range | Notes |
| --- | --- | --- |
| `Minmod` | `[0, 1]` | Most diffusive. |
| `VanLeer` *(default)* | `[0, 2)` | Smooth harmonic mean. |
| `VanAlbada` | `[0, (1+√2)/2]` | Smooth ratio law (~`1.207` max). |
| `MonotonizedCentral` | `[0, 2]` | Centered MC limiter. |
| `Koren` | `[0, 2]` | Limited 3rd-order biased law. |
| `Superbee` | `[0, 2]` | Most compressive. |

On multidimensional meshes, TVD limits along the cell-to-opposite line only; pair it with a cell limiter (Section 3) to bound the full reconstructed trace including the skew term.

## 2. Evaluate a face

### Direct evaluation at one point

Inside a kernel, pass a side descriptor and value pack (`offset` points from the base cell centroid to the evaluation point):

```cpp
namespace rec = krona::numerics::reconstruction;

const rec::PointSide side{cell, offset};
const auto state = rec::evaluate_side<Real>(rec::Linear{gradients}, side, values);
// Or just one component's correction:
const auto delta = rec::evaluate_increment<Real>(rec::Linear{gradients}, side, values, 0);
```

### Mesh faces (`Trace` and `FaceTraces`)

`Trace{sides, formula}` pairs a formula with a mesh side provider. `FaceTraces{inner_trace, boundary_trace, data}` holds both bindings and shares a `StencilData` borrowed from the mesh view. Values are passed at evaluation time, so one `FaceTraces` can be reused across compatible packs.

```cpp
const rec::StencilData data(mesh_view);
const auto linear = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
const auto traces = rec::FaceTraces{linear, linear, data};

traces.template validate_inner<Exec>(values);
traces.template validate_boundary<Exec>(values);

// Inside kernels (local face indices):
const auto pair   = traces.template inner_values<Real>(values, rec::FacePoint<>{inner_face});
const auto inside = traces.template boundary_values<Real>(values, rec::FacePoint<>{boundary_face});
```

- `pair` is a `SidePair` with `pair.left` (owner) and `pair.right` (neighbor; may be a ghost).
- For a single component's increment: `inner_increment<Real>(values, point, side, c)` (`FaceSide::Owner` or `FaceSide::Neighbour`) or `boundary_increment<Real>(values, point, c)`.
- `FacePoint<>{face}` selects the face centroid; set `.offset` (relative to the centroid) for another point, and `.slot` if a custom provider stores per-point data (built-in providers ignore `slot`).

| Mesh side provider | What it builds |
| --- | --- |
| `CellSides{}` | `CellSide` (base cell index only, for `FirstOrder`). |
| `PointSides{}` | `PointSide` (base cell + offset to the face point, for `Linear` / `Quadratic`). |
| `LineSides{}` | `LineSide` (base cell, opposite sample, offset, span, and fraction `t`). |

`StencilData` borrows grouped `FaceCells`, `CellGeometry`, and `FaceGeometry` arrays.

- **Inner faces (`LineSides`):** intersects the owner-to-neighbor segment with the plane through the evaluation point (`dot(span, normal) != 0`, `0 <= t <= 1`) and assigns complementary fractions `t` and `1 - t`. An explicit `LineSide` with default `fraction = -1` projects `offset` onto `span`.
- **Boundary faces (`LineSides`):** uses the stored boundary sample at index `n_cells + (face - n_inner_faces)` (`n_cells` includes ghosts) with `fraction = 1` and shifts to `.offset` via skew. Use `PointSides` on boundaries to extrapolate from the owner cell alone.

See [scalar convection](../transport/scalar/transport-scalar-convection.md#7-reconstruction-and-quadrature) and [Euler](../transport/transport-euler.md#3-higher-order-reconstruction-and-quadrature) for operator integration.

## 3. Prepare and use cell factors

Cell limiters scale a cell's **entire** reconstruction increment by one factor in `[0, 1]` so the trace stays within the minimum/maximum over that cell and its sample list. If any factor is `0`, `Limited` skips evaluating the wrapped formula for that component (or skips the whole coupled call when all factors are `0`).

`MeshCellStencil` gathers samples from each owned cell's `CellFaces` rows (face neighbors plus physical boundary faces) and checks each face centroid on that cell's side. **Fill the extended boundary-face value slots even if the boundary formula only reads the owner cell.**

```cpp
const auto cell_stencil = rec::MeshCellStencil(mesh_view, connectivity_view);
const auto raw = rec::FaceTraces{
    rec::Trace{rec::LineSides{}, rec::Tvd{gradients}},
    rec::Trace{rec::PointSides{}, rec::Linear{gradients}}, data};

rec::compute_limiters_async<Real>(exec, values, cell_stencil, rec::FaceChecks{raw}, factors);
const auto limited = rec::limited(raw, factors);
```

### Options for `compute_limiters_async`

- **Check points:**
  - `FaceChecks{raw}` — checks the same formulas and centroids the flux uses.
  - `QuadratureFaceChecks{raw, quadrature_rule}` — checks every quadrature point on each incident face (`point_count(face)`, `point(face, slot)`).
  - `PointChecks{formula, value_entries}` — checks one unlimited formula at arbitrary point descriptors supplied by a custom stencil.
- **Limiter policy:**
  - `BarthJespersen{}` *(default)* — enforces sampled bounds at every checked point (up to rounding).
  - `Venkatakrishnan{reg}` — smooth limiter (default `ZeroRegularization{}`; returns `3/4` at the bound when `epsilon = 0`). Pass `ConstantRegularization<Real>{epsilon}` in the variable's units, or a custom callable taking `LimiterContext<Real>`.
- **Coupling & range:**
  - `Componentwise{}` *(default)* — one factor per variable.
  - `SharedMinimum{}` — minimum factor across all variables, written to either a single shared output component or every component of `output`.
  - `CellRange{begin, end}` — optional half-open subset of owned cells (entries outside keep previous values; `output.size() >= end`).
- Mixed-precision writable packs are supported as `output`.

### Required order of operations

1. Halo-exchange cell averages and fill physical-face samples.
2. Compute owned gradients/Hessians, then call `compute_limiters_async` for owned factors (same `exec` or synchronize between steps).
3. Halo-exchange the derivatives and limiter factors needed on ghost sides before running the flux kernel.

`compute_limiters_async` allocates no temporaries, does **not** fence, and requires `factors` storage to be disjoint from all inputs.

## 4. Fit a quadratic

A mean-preserving quadratic starts from cell average $\bar{q}_i$. With displacement $r$ from the volume centroid and central second-moment tensor $M_i = \langle r r^T \rangle_i$:

$$\bar{q}_i + g_i \cdot r + \tfrac{1}{2} H_i : (r r^T - M_i).$$

Fitting requires matching each sample cell's average $\bar{q}_j$ (centroid displacement $d_{ij}$ from $i$ to $j$):

$$\bar{q}_j - \bar{q}_i = g_i \cdot d_{ij} + \tfrac{1}{2} H_i : (d_{ij} d_{ij}^T + M_j - M_i).$$

Only geometry enters the least-squares matrix. The host builder runs column-pivoted double-precision QR once per mesh to compute **9 weights per sample** (shared across all variables). Whenever cell averages change, the GPU kernel multiplies those weights by `q_j - q_i` to update gradients and Hessians.

### Setup (once per mesh / numbering)

```cpp
#include <krona/numerics/reconstruction/quadratic.hpp>
#include <krona/numerics/reconstruction/quadratic/host/mesh_stencil.hpp>
#include <krona/mesh/device/aux_storage.hpp>

const auto adj     = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellCellsByFace);
const auto moments = mesh::host::build_aux_geometry(host, mesh::AuxGeomType::CellSecondMoments);
const auto stencil = rec::build_mesh_quadratic_stencil(host, adj, moments); // QuadraticStencilOptions{}

const rec::QuadraticPlan plan(stencil, exec); // Uploads and fences; host stencil may be freed.
const mesh::device::AuxGeometryStorage moment_storage(moments, exec);
rec::QuadraticCoefficients<Exec, decltype(values)::components> coeffs(
    exec, static_cast<std::size_t>(host.n_cells));
const auto quadratic = coeffs.formula(moment_storage.view().cell_second_moments);
```

- `QuadraticStencilOptions`: `max_rings = 3` (face-neighbor layers tried), `relative_rank_tolerance = 1e-10`.
- If a cell's stencil lacks rank for 9 coefficients, the builder falls back to `PolynomialDegree::Linear` (zero Hessian), then `Constant` (zero gradient and Hessian). Inspect `stencil.degree[i]`.
- `CellCellsByFace` expands through owned cells and stops at ghosts (ghosts still contribute as samples). Rebuild after mesh geometry or numbering changes.
- `QuadraticPlan<Exec, WeightReal>` defaults to `GeometryReal` (checks overflow when narrowing from `double`). The fitting kernel defaults to `AccumulationReal` for dot products.
- For a custom graph, call `build_quadratic_stencil(geometry, adjacency, owned, options)` with `CellVolumeMoments` and `CellAdjacency`.

### Per-step update and halo exchange

`QuadraticCoefficients` owns one 9-component field per variable, ordered **`gx, gy, gz, Hxx, Hyy, Hzz, Hxy, Hxz, Hyz`**:

```cpp
for (const auto& field : coeffs.field_views())
    derivatives_halo.add_field(field);
derivatives_halo.prepare();
```

1. Halo-exchange cell averages.
2. Run `rec::compute_quadratic_coefficients_async(exec, plan, values, coeffs, range = {})` (no fence).
3. Halo-exchange `derivatives_halo` so ghost cells have valid gradients and Hessians, then evaluate `quadratic` with `PointSides` or `PointSide`.

`field_views()`, `gradients()`, `hessians()`, and `formula(moments)` delete their `const &&` overloads to prevent dangling views—keep `coeffs` alive while any formula or halo exchanger uses it. See [mesh auxiliary geometry](../mesh/mesh-host.md#5-auxiliary-geometry), [halo exchange](../halo/halo.md), and the [quadratic MPI test](../../tests/numerics/reconstruction/quadratic/test_mpi.cpp).

## 5. Prepare QUICK weights

QUICK fits a 1D parabola through three samples ordered `(upstream, base, downstream)` using coordinates projected onto one axis (collinearity is not required, though off-line samples introduce transverse error).

- **`cell_average_quick_stencil(samples, centres, variances, target, tol = 64 * eps)`** — uses central variance $e^T M_i e$ along that axis. Unit cells at `-1, 0, 1` give weights `(-1/6, 5/6, 1/3)` at `0.5`.
- **`point_quick_stencil(samples, centres, target)`** — point-value form (zero variance). Same stencil gives `(-1, 6, 3) / 8`.

```cpp
const auto side = rec::cell_average_quick_stencil<double>(
    {13, 14, 15}, {-1.0, 0.0, 1.0}, {1.0/12, 1.0/12, 1.0/12}, 0.5);
krona::mpi::require(side.valid, "QUICK stencil must be valid");
const auto state = rec::evaluate_side<Real>(rec::Quick{}, side, values);
```

Check `side.valid` before use; invalid geometry, near-singular fits, or nonfinite weights return `valid = false` with `NaN` weights (`Quick::increment` asserts `side.valid`). On a mesh, wrap prepared `ThreePointStencil`s in a custom inner side provider and use a separate boundary formula (such as `Linear`).

## 6. Supply your own stencils

**Face side providers** (used inside `Trace` / `FaceTraces`):

| Kind | Required methods |
| --- | --- |
| Inner | Device `inner_side(data, point, side)`, host `inner_extents(data)`. Optional device `inner_pair(data, point)` to share work across both sides. |
| Boundary | Device `boundary_side(data, point)`, host `boundary_extents(data)`. |

`inner_extents` / `boundary_extents` return `StencilExtents{base_cells, value_entries}` — array lengths in local index space covering all base cells and all extra sample indices (e.g. ghosts or boundary slots). Set `value_entries = 0` for point-only stencils.

**Custom formulas:** implement device `increment<Real>(side, values, component)` and/or coupled `increments<Real>(side, values)` returning `Kokkos::Array<Real, Values::components>` (if both exist, they must agree). For host validation, implement `visit_inputs(visitor, extent)` calling `visitor(name, provider, length[, InputComponents])`:

- `InputComponents::PerVariable` — one component per variable.
- `InputComponents::SharedOrPerVariable` — one shared component or one per variable.
- `InputComponents::Any` *(default)* — skip component-count check (e.g. cell moments).

Providers may expose `memory_space`, `size()`, and `components` so `validate_*` checks accessibility and bounds.

**Custom limiter stencils:** implement `owned_cells()`, `required_value_entries()`, `sample_count(cell)`, `sample(cell, slot)`, `point_count(cell)`, and `point(cell, slot)` (returning `FaceCheckPoint` for `FaceChecks`/`QuadratureFaceChecks`, or formula descriptors for `PointChecks`). A custom limiter functor takes `LimiterContext<Real>` and returns a finite factor in `[0, 1]`.
