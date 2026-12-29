# Scalar convection

`krona::transport::scalar::convection` adds finite-volume convection of one scalar to a linear system or a matrix-free residual. You supply the face mass flux and, optionally, a reconstruction policy. It does not compute velocity, gradients, limiters, or a linear solution.

Link `krona::transport_scalar_convection` (or `krona::transport_scalar`). It does not depend on Trilinos; link `krona::linalg` explicitly when using KRONA matrices or linear solvers.

## Contents

- [1. Discretization and signs](#1-discretization-and-signs)
- [2. Objects and ownership](#2-objects-and-ownership)
- [3. Quick start](#3-quick-start)
- [4. Matrix-free residual and halo overlap](#4-matrix-free-residual-and-halo-overlap)
- [5. Assemble and solve](#5-assemble-and-solve)
- [6. Inflow and boundary profiles](#6-inflow-and-boundary-profiles)
- [7. Reconstruction and quadrature](#7-reconstruction-and-quadrature)
- [8. Deferred correction with a fixed matrix](#8-deferred-correction-with-a-fixed-matrix)
- [9. Completion and diagnostics](#9-completion-and-diagnostics)

## 1. Discretization and signs

For cell $K$, let $m_{Kf}$ be the area-integrated mass flow rate through face $f$, positive out of $K$. Convection adds the negative outward scalar flux to the integrated residual ($r = b - A\phi$):

$$r_K^{\mathrm{conv}} = -\sum_{f \in \partial K} m_{Kf}\,\phi_f.$$

The flux provider returns `m` (density and area already included) along the stored owner-outward normal:

- On an **inner face**, `m > 0` selects the owner as donor; `m < 0` selects the neighbour.
- On a **boundary face**, `m > 0` is outflow and `m < 0` is inflow (including backflow on an outlet patch).

The matrix is always first-order donor-cell upwind with `m` held fixed. A reconstructed value is `phi_donor + increment`, with `increment` placed on the RHS:

| Face case | Matrix contribution | RHS contribution |
| --- | --- | --- |
| Inner, owner row | Diagonal `max(m, 0)`, neighbour `min(m, 0)` | `-m * increment` |
| Inner, neighbour row | Opposite flux sign, same physical donor | `m * increment` |
| Boundary outflow (`m > 0`) | Diagonal `m` | `-m * increment` |
| Boundary inflow (`m < 0`) | None | `-m * prescribed_value` |

Zero flux skips reading the scalar, reconstruction, and inflow provider. Output is integrated (not divided by cell volume).

## 2. Objects and ownership

| Object | Role |
| --- | --- |
| `ConvectionPlan<Exec, Real>` | Validates and borrows device mesh, owned `CellFaces`, communicator, and execution instance. |
| `ConvectionOperator<Exec, Real, Rule>` | Holds the plan by value and an optional face integration rule (`Rule = CentroidIntegration` by default). |
| `FaceMassFlux{view}` | Reads mass flux by local face ID from an accessible rank-1 view covering `n_faces` (strides allowed). |
| `UniformMassFlux<Real>{value}` | Returns the same signed mass flux on every face (not a uniform velocity field). |
| Custom flux callable | Device-callable `flux(context)` for both `InteriorFaceContext` and `boundary::FaceContext`. |
| `FixedValueInflow` | Reads a prescribed inlet value or the backflow value of an `Outlet`. |
| `NoReconstruction` | Default reconstruction; pure donor-cell upwind. |
| `Reconstruction` / `make_reconstruction()` | Binds `numerics::reconstruction::FaceTraces` and a value pack, selecting one scalar component. |
| `AssemblyStatus<Exec>` | Checks both scalar and [balance](../transport-balance.md) diagnostics. |

Plans and operators allocate no field, graph, matrix, or face-work buffers. Keep the mesh, auxiliary connectivity, communicator, and all borrowed provider views alive until queued kernels finish. `FaceMassFlux` stores its view by value (managed views retain ownership).

Convection and diffusion use separate plans: convection does not require cell geometry or cached diffusion metrics.

## 3. Quick start

MPI and Kokkos must be active, and `host` must be a prepared mesh partition with grouped faces. Use one execution instance for inputs, operator calls, and status.

```cpp
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/transport/scalar/convection/operator.hpp>

using namespace krona;
namespace ts = transport::scalar;
namespace cv = ts::convection;
namespace bc = boundary::scalar;
namespace rec = numerics::reconstruction;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;

Exec exec{};
const auto comm = mpi::CommView::world();
mesh::device::MeshStorage<Exec> mesh(
    host, {.data = mesh::device::MeshData::FiniteVolume}, exec);
const auto m = mesh.view();
const auto host_conn = mesh::host::build_aux_connectivity(
    host, mesh::AuxConnType::CellFaces);
mesh::device::AuxConnectivityStorage<Exec> conn(host_conn, exec);

cv::ConvectionPlan<Exec, Real> plan(m, conn.view(), comm, exec);
cv::ConvectionOperator<Exec, Real> convection(plan);
ts::AssemblyStatus<Exec> status(exec);

boundary::BoundaryLayout<Exec, Real> layout(host, m, exec);
bc::Manager<Exec, Real> boundary(layout);
for (const auto& patch : layout.catalog().patches())
    boundary.set(patch.range.patch_id, bc::FixedValue<Real>{2});
if (layout.catalog().needs_unlabelled())
    boundary.set_unlabelled(bc::FixedValue<Real>{2});
boundary.finalize();
```

Requirements:

- `ConvectionPlan` needs grouped faces, `FaceCells`, `FaceGeometry`, and complete owned `CellFaces`. If cell geometry is attached, the boundary manager must share those same cell-centre arrays too.
- The boundary manager must borrow the same owner and face-geometry arrays as the plan (not just matching sizes).
- Assign every labelled patch (even locally empty ones) and unlabelled faces when present, then call `finalize()`.
- Rebuild the plan after topology, numbering, or geometry changes.

Example flux functor for a uniform velocity along `x` (define at namespace scope):

```cpp
struct XVelocityFlux {
    Real density = 1, velocity = 3;
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const
    { return density * velocity * c.nx * c.area; }
};
const auto flux = XVelocityFlux{Real{1}, Real{3}};
```

`InteriorFaceContext<Real>` provides `face`, `owner`, `neighbour`, `x/y/z`, `nx/ny/nz`, `area`, and `time`. Boundary faces pass `boundary::FaceContext<Real>`. On MPI interface faces, both ranks' copies must agree on the physical mass flux with their respective normal signs; convection does not reconcile them.

## 4. Matrix-free residual and halo overlap

```cpp
Kokkos::View<Real*, Space> q("q", m.sizes.n_cells);       // Owned + current MPI ghosts.
Kokkos::View<Real*, Space> residual("r", m.sizes.n_own);  // Owned only.
Kokkos::deep_copy(exec, q, Real{2});
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
convection.add_residual_async(q, residual, boundary, status, flux);
(void)status.check();
```

Input and output may be strided rank-1 views, and **must not overlap** (runtime checks only catch identical starting pointers, not partial/strided aliases). Output is incremented, never zeroed.

To overlap MPI halo exchange with interior work, split inner faces using a half-open `krona::transport::FaceRange{begin, end}`. With grouped faces, `[0, n_internal_faces)` holds owned–owned faces and `[n_internal_faces, n_inner_faces)` holds owned–ghost faces. `{}` covers all inner faces; `{begin, -1}` runs through `n_inner_faces`.

```cpp
const transport::FaceRange owned_faces{0, m.sizes.n_internal_faces};
const transport::FaceRange interface_faces{m.sizes.n_internal_faces, m.sizes.n_inner_faces};

status.begin_async();
halo_exchange.start();
convection.add_inner_residual_async(q, residual, status, owned_faces, flux, reconstruction);
convection.add_boundary_residual_async(q, residual, boundary, status, flux, reconstruction);
halo_exchange.finish_async();
convection.add_inner_residual_async(q, residual, status, interface_faces, flux, reconstruction);
(void)status.check();
halo_exchange.wait();
```

Use the same execution instance for halo unpacking and convection, and make sure every input read by the early calls (including any ghost values referenced by custom stencils) is already valid. For `add_boundary_residual_async()`, the base scalar view only needs `n_own` entries, though providers and reconstruction still need whatever they read.

The same inner/boundary split exists for system (`add_inner_system_async`, `add_boundary_system_async`), matrix-only (`add_inner_jacobian_async`, `add_boundary_jacobian_async`), and correction (`add_inner_correction_async`, `add_boundary_correction_async`) calls. Full calls scan owned cells' face lists once; split calls scan once per nonempty range.

## 5. Assemble and solve

```cpp
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/transport/assembly/adapter.hpp>

linalg::FaceAssemblyPlan<Exec> assembly(host, comm, exec);
linalg::CsrMatrix<SolverReal, Exec> matrix(assembly.pattern());
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution());
const auto target = transport::assembly::make_system_view(matrix, rhs, assembly, exec);
Kokkos::deep_copy(exec, target.values, SolverReal{0});
Kokkos::deep_copy(exec, target.rhs, SolverReal{0});

status.begin_async();
convection.add_system_async(target, boundary, status, flux);
// Add diffusion, transient, and source terms to the same initialized target.
(void)status.check();
matrix.commit();
rhs.commit();

linalg::Vector<SolverReal, Exec> x(matrix.distribution());
x.copy_from_component(q, exec);
linalg::SolverOptions options;
options.method = "GMRES";
options.relative_tolerance = 1e-6;
options.preconditioner = "RELAXATION";
linalg::Solver<decltype(matrix)> linear(matrix, options);
const auto solved = linear.solve(rhs, x);
if (solved.converged)
    x.copy_to_component(q, exec); // Owned values only; refresh MPI ghosts afterwards.
```

All calls are additive — initialize `target.values` and `target.rhs` once before the batch. `assembly` must match the convection mesh's local cell and face numbering. `make_system_view()` requires the matrix to share `assembly.pattern()` and the RHS to share the matrix's distribution. CSR selects component zero. For BSR, one component selects a diagonal pair. Pass `exec, equation, variable` to select any [block entry](transport-scalar-diffusion.md) and the RHS of the equation row.

To use your own backend without Trilinos, construct `transport::assembly::SystemView{values, rhs, entries}` (or `transport::assembly::MatrixView{values, entries}` for Jacobian calls) from writable rank-1 Kokkos views. `rhs` must have extent `n_own`, and `entries` must supply:

| Member | Extent | Maps to |
| --- | --- | --- |
| `diagonal(cell)` | `n_own` | Diagonal entry of owned cell `cell` |
| `owner_entries(face)` | `n_inner_faces` | Owner row, neighbour column |
| `neighbour_entries(face)` | `n_internal_faces` | Neighbour row, owner column (owned–owned faces) |

To assemble an update equation around an iterate `phi_iterate`, use the matrix-only helpers (`add_jacobian_async`, `add_inner_jacobian_async`, `add_boundary_jacobian_async`) together with the residual:

```cpp
convection.add_jacobian_async(target, boundary, status, flux, time);
convection.add_residual_async(phi_iterate, target.rhs, boundary, status, flux, reconstruction, inflow, time);
```

## 6. Inflow and boundary profiles

Convection has no separate profile registry — it reads profiles through the scalar boundary manager and `FixedValueInflow`.

- `FixedValueInflow` reads `FixedValue<Real, Provider>` and `convection::Outlet{backflow}`. The latter keeps a zero normal gradient for diffusion. Its backflow argument can be a number or a face profile. If an actual inflow face (`m < 0`) has a gradient or flux condition, `status.check()` rejects the batch unless you supply a custom inflow callable.
- Outflow (`m > 0`) and zero flux never sample the inflow policy.
- Per-face `PatchValues` views must have exact **local** patch length (`range.end - range.begin`, zero when locally empty). See [BOUNDARY-SCALAR.md](../../boundary/boundary-scalar.md#5-profiles) for details on `PatchValues`, analytic providers, and registering condition types in `Manager`.

Custom inflow fallback (must be device-copyable and compile for every condition type registered in `Manager`):

```cpp
struct MyInflow {
    template<class Context, class Condition>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c,
                                           const Condition& condition) const {
        if constexpr (bc::is_fixed_value<Condition>)
            return cv::FixedValueInflow{}(c, condition);
        return Real{2} + c.time;
    }
};

status.begin_async();
convection.add_residual_async(q, residual, boundary, status, flux,
    cv::NoReconstruction{}, MyInflow{}, Real{0.5});
(void)status.check();
```

## 7. Reconstruction and quadrature

Compute reconstruction inputs (gradients, slopes, limiters) and exchange their ghost values before launching convection.

### Linear, TVD, and QUICK traces

```cpp
#include <krona/fields/field_storage.hpp>
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>

const rec::StencilData stencil(plan.mesh_view());
const auto slopes = rec::gradient_pack(dq.view());
const auto linear = rec::Trace{rec::PointSides{}, rec::Linear{slopes}};
const auto traces = rec::FaceTraces{linear, linear, stencil};
const auto reconstruction = cv::make_reconstruction(traces, fields::pack(q));

status.begin_async();
convection.add_residual_async(q, residual, boundary, status, flux, reconstruction);
(void)status.check();
```

Use `make_reconstruction(traces, values, component)` when selecting one variable from a multi-component pack; it must match the field passed to convection.

For TVD/MUSCL with a cell limiter, size `q` with `boundary.required_field_size()` and fill physical-face slots before calling `compute_limiters_async`:

```cpp
fields::FieldStorage<Real, 1, Exec> theta(
    "limiter", static_cast<std::size_t>(m.sizes.n_cells), fields::FieldLocation::Cell, exec);
const auto factors = fields::pack(theta.view());
const auto values = fields::pack(q);
const auto cell_stencil = rec::MeshCellStencil(plan.mesh_view(), plan.connectivity_view());
const auto raw = rec::FaceTraces{
    rec::Trace{rec::LineSides{}, rec::Tvd{slopes}}, linear, stencil};

rec::compute_limiters_async<Real>(exec, values, cell_stencil, rec::FaceChecks{raw}, factors);
// Exchange theta and slopes before evaluating ghost traces.
const auto limited_tvd = cv::make_reconstruction(rec::limited(raw, factors), values);
```

See [NUMERICS-RECONSTRUCTION.md](../../numerics/numerics-reconstruction.md) for QUICK weights and custom stencils.

### Multi-point face quadrature

Pass a prepared face quadrature rule as the third template argument and second constructor argument of `ConvectionOperator`:

```cpp
cv::ConvectionOperator<Exec, Real, decltype(rule)> convection(plan, rule);
```

- `rule` must cover every local face (`rule.size() == n_faces`).
- Each sample evaluates its own sign of `m` and donor, integrating the upwind matrix, reconstruction increments, and inflow values over the same points.
- A flux provider may define `at_point(context, slot)` where `context.area` is the sample's quadrature weight and the return value already includes that weight. Without `at_point`, the face-integrated rate from `operator()(context)` is split across samples proportionally to area weight.
- `make_reconstruction()` already supports quadrature `FacePoint<>` arguments. A custom reconstruction must provide `interior<Real>(FacePoint<>, from_owner)` and `boundary<Real>(FacePoint<>)`.
- Pair quadrature rules with `QuadratureFaceChecks{traces, rule}` when computing cell limiters.

## 8. Deferred correction with a fixed matrix

To keep the upwind matrix fixed across outer iterations:

1. Assemble the base system with `NoReconstruction` (including prescribed inflow, sources, and other fixed terms), commit the matrix, and save `base_rhs`.
2. On each outer pass, update reconstruction inputs, restore `base_rhs`, and add the reconstruction increment:

```cpp
const auto b = Kokkos::subview(rhs.overwrite(exec), Kokkos::ALL(), 0);
Kokkos::deep_copy(exec, b, base_rhs);
status.begin_async();
convection.add_correction_async(b, boundary, status, flux, reconstruction);
(void)status.check();
rhs.commit();
// Solve using the committed matrix, then refresh ghosts externally.
```

`add_correction_async()` writes only the inner and outflow reconstruction increments; it does not repeat prescribed inflow or modify the matrix. Rebuild the base matrix when mass flux changes, and refresh `base_rhs` when inflow or other fixed terms change.

## 9. Completion and diagnostics

| Operation | Completion / defaults |
| --- | --- |
| `ConvectionPlan(...)` | Blocking local validation; no MPI collective. |
| `ConvectionOperator(...)` | Stores plan and rule; no kernel launch or fence. |
| `status.begin_async()` | Queues diagnostic reset; does not clear equation arrays. |
| `add_*_async()` methods | Host checks and kernel submission; no fence, halo exchange, collective, or commit. |
| `status.check()` | Fences the execution instance and fails via `mpi::require` on local errors. |

Default trailing arguments by method family:

| Methods | Defaults |
| --- | --- |
| `add_system_async`, `add_boundary_system_async`, `add_residual_async`, `add_boundary_residual_async` | `reconstruction = NoReconstruction{}`, `inflow = FixedValueInflow{}`, `time = 0` |
| `add_inner_system_async`, `add_inner_residual_async` | `reconstruction = NoReconstruction{}`, `time = 0` |
| `add_jacobian_async`, `add_inner_jacobian_async`, `add_boundary_jacobian_async` | `time = 0` |
| `add_correction_async`, `add_inner_correction_async`, `add_boundary_correction_async` | `reconstruction` required, no inflow argument, `time = 0` |

Pass preceding policy arguments explicitly when supplying `time`.

Always wrap contributions on the same execution instance in one `begin_async()` → `add_*_async()` → `check()` batch. Device diagnostics reject nonfinite mass fluxes, used inflow values, increments, and invalid or overflowing additions. In matrix assembly, a nonzero flux must also remain finite and nonzero after conversion to the matrix scalar type. Failed batches are not rolled back. `Status` destruction waits for unchecked work but does not replace calling `check()`.
