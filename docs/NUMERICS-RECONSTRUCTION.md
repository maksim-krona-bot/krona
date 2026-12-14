# Reconstruction

Reconstruction starts from a cell value and adds a correction to estimate the field at a point. At an inner face, the owner and neighbour each give a value at the same point. These are the two face traces. At a physical boundary, reconstruction gives the trace from the adjacent cell. The flux operator uses that trace and the boundary condition.

Include `krona/numerics/reconstruction/reconstruction.hpp` and link `krona::reconstruction` to evaluate a formula with your own stencil. For the mesh adapters, include `krona/numerics/reconstruction/mesh.hpp` and link `krona::reconstruction_mesh`.

## Contents

- [1. Formulas and their inputs](#1-formulas-and-their-inputs)
- [2. Evaluate a face](#2-evaluate-a-face)
- [3. Prepare and use cell factors](#3-prepare-and-use-cell-factors)
- [4. Fit a quadratic](#4-fit-a-quadratic)
- [5. Prepare QUICK weights](#5-prepare-quick-weights)
- [6. Supply your own stencils](#6-supply-your-own-stencils)

## 1. Formulas and their inputs

Pass cell values in a `fields::pack(...)`. The same formula works with a scalar pack or with several components, such as the five Euler primitives `p, u, v, w, T`. All inputs use the same local cell indices. Gradients, Hessians and per-variable factors also follow the value component order.

| Formula | Correction from the base value | Side descriptor |
| --- | --- | --- |
| `FirstOrder{}` | Zero. | `CellSide` |
| `Linear{gradients}` | Gradient dotted with the displacement to the point. | `PointSide` |
| `MusclKappa{gradients}` | Blend of the local derivative and the jump to the opposite sample, with an optional skew correction. The default kappa is 1/3. | `LineSide` |
| `Tvd{gradients}` | Jump scaled by a slope-ratio limiter, with an optional skew correction. Defaults to Van Leer. | `LineSide` |
| `Quadratic{gradients, hessians, moments}` | Linear and quadratic terms that preserve the base cell average. | `PointSide` |
| `Quick{}` | Weighted differences from two additional samples. | `ThreePointStencil` |

Use `gradient_pack(g)` for `3*N` packed derivatives stored as `3*c + axis` for variable `c`. Use `gradients(gx, gy, gz)` when the axes already have separate packs. The adapters borrow the original storage.

### Line schemes

For a base cell with gradient $g$, let $d$ point to the opposite sample, $s$ point to the evaluation point, and $t$ be the fraction along $d$ where the line meets the face plane. The default `LinearSkewCorrection` adds $g\cdot(s-td)$ to move from the line to the requested point. `NoSkewCorrection` sets this term to zero. **Both schemes use the gradient of the base cell, not the average with the neighbor(!!!)**

If $J$ is the opposite value minus the base value, MUSCL uses $t[(1-\kappa)g\cdot d+\kappa J]$ along the line. TVD uses $t\psi(r)J$ with $r=2(g\cdot d)/J-1$ by default, and scales the skew term by $\min(1,\psi(r))$. At exactly zero jump, TVD returns the skew correction alone. The slope limiter recovers the usual 1D TVD formula at uniform midpoints. On multidimensional meshes, TVD computes the slope ratio along the line from the base cell to the opposite sample. Use the Barth–Jespersen cell limiter to keep the full reconstructed value, including the skew correction, within the sampled bounds at each checked face point.

## 2. Evaluate a face

If you already know the base cell and the point, evaluate directly inside a kernel. Here `offset` points from the cell's volume centroid to the evaluation point.

```cpp
namespace rec = krona::numerics::reconstruction;

// Inside the consuming kernel, with values and gradients already prepared.
const rec::PointSide side{cell, offset};
const auto state = rec::evaluate_side<Real>(rec::Linear{gradients}, side, values);
```

The result contains the reconstructed values in pack order. To get only the additive correction for component `c`, call `evaluate_increment<Real>(formula, side, values, c)`.

For mesh faces, a `Trace` pairs a formula with the object that builds its side descriptor. `FaceTraces` holds one such pair for inner faces and one for physical faces. Both can share a `StencilData` built from the mesh view. Pass the values when evaluating so the same traces can be used with another compatible pack.

```cpp
const rec::StencilData data(mesh_view);
const auto linear = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
const auto traces = rec::FaceTraces{linear, linear, data};
traces.template validate_inner<Exec>(values);
traces.template validate_boundary<Exec>(values);

// Inside the consuming kernels, using local face indices.
const auto pair = traces.template inner_values<Real>(values, rec::FacePoint<>{inner_face});
const auto inside = traces.template boundary_values<Real>(values, rec::FacePoint<>{boundary_face});
```

`pair.left` is the owner trace and `pair.right` is the neighbour trace. On an MPI interface the neighbour is a ghost. For one component on a chosen side, use `inner_increment<Real>(values, point, side, c)` with `FaceSide::Owner` or `FaceSide::Neighbour`, or `boundary_increment<Real>(values, point, c)`.

`FacePoint<>{face}` selects the face centroid. Set `offset` to a displacement from that centroid to evaluate elsewhere on the face. For a quadrature point, pass its displacement and set `slot` to its index within the face if your provider stores data for each point. The built-in providers ignore `slot`. `PointSides` converts the displacement to the cell-relative offset used by `Linear` and `Quadratic`.

| Mesh provider | What it builds |
| --- | --- |
| `CellSides{}` | The base cell index for first-order reconstruction. |
| `PointSides{}` | The base cell index and displacement to the point. |
| `LineSides{}` | The base and opposite sample indices, the displacement to the point, and the oriented line and face fraction. |

`StencilData` borrows grouped `FaceCells`, `CellGeometry` and `FaceGeometry` arrays. `LineSides` intersects the centre-to-centre segment with the plane through the evaluation point and uses complementary fractions for the two sides. For an explicit `LineSide`, omit the fraction to use orthogonal projection onto the span. At a physical face, `LineSides` uses the stored boundary sample at the centroid and fraction 1. Its sample index is `n_cells + face - n_inner_faces`, with `n_cells` including ghosts. Use a `PointSides` boundary trace to extrapolate from the owner using only its value and derivatives.

The scalar convection adapter selects one component and evaluates the upwind correction. The Euler adapter evaluates all five primitive variables. Both use face centroids. See [scalar convection](TRANSPORT-SCALAR-CONVECTION.md#8-reconstruction) and [Euler](TRANSPORT-EULER.md#3-configure-higher-order-reconstruction).

## 3. Prepare and use cell factors

For each owned cell and variable, the limiter starts with the cell average and finds the minimum and maximum over that cell and its sample list. It then evaluates the unlimited correction at each check point and keeps the smallest factor. For example, if the cell value is 2, the upper bound is 3, and a face correction would add 2, Barth–Jespersen allows a factor of $1/2$. A stricter face can reduce that factor further. The final factor scales the whole correction on every face of that cell.

`MeshCellStencil` uses the owned `CellFaces` rows. For each cell, the limiter takes the minimum and maximum over its own value, the values in its face neighbours, and the stored values on its physical boundary faces. The centroid of that face is a check point on the side belonging to the cell. Supply an extended value pack **with the physical-face slots filled, even when the boundary formula itself only reads the owner cell.**

```cpp
const auto cell_stencil = rec::MeshCellStencil(mesh_view, connectivity_view);
const auto raw = rec::FaceTraces{
    rec::Trace{rec::LineSides{}, rec::Tvd{gradients}},
    rec::Trace{rec::PointSides{}, rec::Linear{gradients}}, data};

rec::compute_limiters_async<Real>(exec, values, cell_stencil, rec::FaceChecks{raw}, factors);
const auto limited = rec::limited(raw, factors);
```

`FaceChecks{raw}` evaluates the same formulas and sides as the flux. Here each physical face checks the linear interior trace regardless of flow direction. The scalar convection operator uses that trace at outflow and evaluates its inflow condition at inflow.

`Componentwise` is the default and writes one factor per variable. With `SharedMinimum`, the smallest factor over all variables is written to either a single shared component or every component of the output pack. Both accept writable mixed-precision destinations. `CellRange` can select a subset of owned cells. The output must cover its end index, and entries outside the range keep their previous values.

`BarthJespersen` bounds the checked trace values to the sampled range up to rounding. `Venkatakrishnan` smooths the response and can reduce a correction that already fits within the bounds. It returns $3/4$ when the correction reaches a bound and the regularization is zero. A positive `ConstantRegularization<Real>{epsilon}` can relax the bounds. Specify `epsilon` in the units of the reconstructed variable. Cell limiters compute their factors from the supplied check points. If only face centroids are checked, even a linear reconstruction can exceed the sampled bounds elsewhere on the face.

After updating the field, prepare the inputs in this order.

1. Exchange the cell averages and fill physical-face samples required by the derivative and limiter stencils.
2. Compute the owned derivatives, then the owned factors. Use the same execution instance for dependent kernels or synchronize between them.
3. Exchange the derivatives and factors that the flux will read on ghost sides. A custom stencil that reads remote derivatives during limiter preparation needs them before step 2 as well.

Limiter preparation queues a kernel with no exchange or temporary work arrays. Keep the input and output allocations alive until the kernel completes, and keep factor storage disjoint from the inputs.

## 4. Fit a quadratic

The quadratic starts from the cell average $\bar q_i$. Let $r$ point from the volume centroid to the evaluation point and let $M_i$ be the volume average of $rr^T$ over that cell. For gradient $g_i$ and Hessian $H_i$, the trace is

$$
\bar q_i + g_i\cdot r + \tfrac12 H_i:(rr^T-M_i).
$$

The average displacement in the cell is zero. Subtracting $M_i$ also makes the quadratic term average to zero, so the reconstructed polynomial still has average $\bar q_i$. Gradients and Hessians are per variable. The six entries of $M_i$ describe the cell geometry and are shared by all variables.

To find the nine derivatives, require the polynomial based in cell $i$ to match the averages of its sample cells. For sample $j$, with centroid displacement $d_{ij}$ from $i$ to $j$, this gives one equation

$$
\bar q_j-\bar q_i
= g_i\cdot d_{ij} + \tfrac12 H_i:(d_{ij}d_{ij}^T+M_j-M_i).
$$

Only the geometry enters the least-squares matrix. The host builder uses double-precision QR to compute nine weights per stencil sample. The weights map value differences to derivatives and are shared by all fields. At each field update the kernel multiplies those weights by the current differences to compute the gradient and Hessian of each variable. Suppose we know the exact cell averages of a quadratic field. If the stencil gives us enough information to determine all nine derivatives, the reconstructed value at any point matches the original field value up to rounding.

### Build the stencil

Call `build_mesh_quadratic_stencil` on each rank with its `MeshPart`, `CellCellsByFace` and `CellSecondMoments`. The mesh and geometry cache provide centroids and moments for owned and ghost cells. The builder produces weights for the owned cells.

With the standard `CellCellsByFace`, the search continues through owned neighbours and stops at ghosts. Ghost cells reached this way still contribute to the fit. At physical boundaries the stencil uses nearby cells inside the domain.

The builder tries up to `max_rings` (three by default). If the available samples do not determine all nine derivatives, it tries a linear fit, then falls back to the cell average. Check `stencil.degree[i]` for the result. Near a rank boundary, the available samples and the degree can depend on the partition. If the base and all sample centroids lie in one plane, the 3D gradient fit also loses rank.

Use `QuadraticPlan` and `AuxGeometryStorage` to make the weights and moments available to the kernels. The plan converts the host weights to its storage type when it uploads them. The default is `GeometryReal`. Use `QuadraticPlan<Exec, float>` to store weights in single precision independently of the mesh geometry. The fit kernel uses `AccumulationReal` by default for its dot products. Rebuild the weights after changing the mesh geometry or local numbering. See [mesh auxiliary geometry](MESH-HOST.md#5-auxiliary-geometry).

```cpp
#include <krona/numerics/reconstruction/quadratic.hpp>
#include <krona/numerics/reconstruction/quadratic/host/mesh_stencil.hpp>
#include <krona/mesh/device/aux_storage.hpp>

// Setup, once for this mesh and local numbering.
const auto neighbours = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellCellsByFace);
const auto moments = mesh::host::build_aux_geometry(host, mesh::AuxGeomType::CellSecondMoments);
const auto stencil = rec::build_mesh_quadratic_stencil(host, neighbours, moments);
const rec::QuadraticPlan plan(stencil, exec);
const mesh::device::AuxGeometryStorage moment_storage(moments, exec);
const auto cells = static_cast<std::size_t>(host.n_cells);
rec::QuadraticCoefficients<Exec, decltype(values)::components> coefficients(exec, cells);
const auto quadratic = coefficients.formula(moment_storage.view().cell_second_moments);
```

For a custom graph, call `build_quadratic_stencil` with the geometry, neighbour rows and owned-cell count. The rows cover a prefix of the geometry that starts with all owned cells. Include rows for any imported cells the search should continue through. Every sample index must refer to an entry in both the geometry and the value pack.

### Update the derivatives and evaluate traces

1. Exchange the current cell averages so every ghost sample used by the fit has its owner's value.
2. Call `rec::compute_quadratic_coefficients_async(exec, plan, values, coefficients)`. It writes the derivatives for the owned cells. The extra space is for the derivatives received from other ranks.
3. Exchange the three gradient and six Hessian components per variable into the ghost slots. Each rank keeps its own weights. Once the derivatives are ready, use the formula with `PointSides` or evaluate it directly with a `PointSide`.

`QuadraticCoefficients` stores one nine-component field per reconstructed variable. Register those fields with `halo::Exchange` during setup. The exchange writes directly to the derivative fields read by the formula.

```cpp
for (const auto& field : coefficients.field_views())
    derivatives_halo.add_field(field);
derivatives_halo.prepare();
```

Use the same local cell order for values, moments and derivatives. Keep `coefficients` alive for the formula and the halo exchanger. The [quadratic MPI test](../tests/numerics/reconstruction/quadratic/test_mpi.cpp) shows both exchanges on a mesh with the standard one-layer halo. See [halo exchange](HALO.md).

## 5. Prepare QUICK weights

QUICK fits a parabola along one coordinate using three samples ordered upstream, base, downstream for the trace being evaluated. The upstream value is an actual stored sample. The helper uses the projected coordinate of each sample centroid, so collinearity is unnecessary for the algebra. Choose a sample on the upstream side in that coordinate. A sample far off the line can carry transverse variation that the 1D fit cannot represent.

Use `cell_average_quick_stencil` for cell averages. Supply the central variance of each sample along the same coordinate ($e^T M_i e$ for unit direction $e$). Three unit-width cells with centroids at $-1,0,1$ give weights $(-1/6,5/6,1/3)$ at $1/2$. For point samples at those same coordinates, `point_quick_stencil` gives $(-1,6,3)/8$.

```cpp
const auto side = rec::cell_average_quick_stencil<double>(
    {13, 14, 15}, {-1.0, 0.0, 1.0}, {1.0/12, 1.0/12, 1.0/12}, 0.5);
krona::mpi::require(side.valid, "QUICK stencil must have a valid fit");
// In the consuming kernel, after the three averages are ready.
const auto state = rec::evaluate_side<Real>(rec::Quick{}, side, values);
```

The builder reports `valid == false` for invalid geometry, a singular or nearly singular fit, or nonfinite weights. Handle that outcome before evaluating `Quick`. For use with a mesh operator, supply an inner side provider that returns the prepared `ThreePointStencil` for each side and point. Choose the boundary formula separately. A linear boundary trace uses the adjacent cell gradient and needs no third sample.

## 6. Supply your own stencils

A face provider returns the descriptor expected by its formula. The two providers in `FaceTraces` can share data via its third member, or store their own data and use the default `NoStencilData`.

| Provider | Required methods |
| --- | --- |
| Inner | Device-callable `inner_side(data, point, side)` and host `inner_extents(data)`. Add `inner_pair(data, point)` to share work when evaluating both traces. |
| Boundary | Device-callable `boundary_side(data, point)` and host `boundary_extents(data)`. |

The extent methods return `StencilExtents{base_cells, value_entries}`. These are array lengths in local index space. For a trace based in cell 2 that also reads samples 1 and 7, use at least `{3, 8}`. The base-cell derivatives need entries through index 2, while the value pack needs entries through index 7. For a point stencil that only reads its base cell, `value_entries = 0` is enough. Use bounds that cover every face and point the provider can return.

A formula implements device-callable `increment<Real>(side, values, component)`, or `increments<Real>(side, values)` returning `Kokkos::Array<Real, Values::components>` for a coupled calculation. If both are present, both must give the same corrections. To validate an auxiliary input, implement host `visit_inputs(visitor, extent)` and call `visitor(name, provider, length, layout)` for each input. Use `extent.base_cells` for a field read on the base cell. `InputComponents::PerVariable` checks for one component per variable. `SharedOrPerVariable` also accepts one shared component. Omit the layout for inputs like cell moments that are independent of component count. Providers can expose `memory_space`, `size()` and `components` for the corresponding checks.

For a custom limiter stencil, report `owned_cells()` and `required_value_entries()`. Give each cell a sample list via `sample_count(cell)` and `sample(cell, slot)`, and a check-point list via `point_count(cell)` and `point(cell, slot)`. With `FaceChecks{traces}` return `FaceCheckPoint` objects that identify the face point and side. With `PointChecks{formula, value_entries}` return the descriptors accepted by the formula and report any extra value extent. Separate point and sample lists let you check several points on a face with one set of bounds. A custom limiter takes `LimiterContext<Real>` and returns a finite factor in `[0, 1]`.