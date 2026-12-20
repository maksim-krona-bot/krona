# Scalar convection

`krona::transport::scalar::convection` adds finite-volume convection of one scalar to a linear system or a matrix-free residual. The application supplies the face mass flux and, optionally, reconstruction inputs. The module does not compute velocity, gradients, limiters or a solution.

## Contents

- [1. Equation and signs](#1-equation-and-signs)
- [2. Objects and dependencies](#2-objects-and-dependencies)
- [3. Prepare the mesh and boundary conditions](#3-prepare-the-mesh-and-boundary-conditions)
- [4. Matrix-free residual](#4-matrix-free-residual)
- [5. Overlap with halo exchange](#5-overlap-with-halo-exchange)
- [6. Assemble and solve](#6-assemble-and-solve)
- [7. Boundary profiles](#7-boundary-profiles)
- [8. Reconstruction](#8-reconstruction)
- [9. Reuse a fixed upwind matrix](#9-reuse-a-fixed-upwind-matrix)
- [10. Asynchrony, diagnostics and storage](#10-asynchrony-diagnostics-and-storage)

## 1. Equation and signs

For cell $K$, let $m_{Kf}$ be the mass flow rate through face $f$, positive out of $K$. The convection operator adds the negative outward scalar flux sum to the integrated residual.

$$r_K^{\mathrm{conv}}=-\sum_{f\in\partial K}m_{Kf}\,\phi_f.$$

The provider returns `m` in the stored owner-outward orientation. This rate already includes density and face area. On an inner face, positive `m` selects the owner and negative `m` selects the neighbour. On a physical boundary, positive `m` is outflow and negative `m` is inflow, including reverse flow on an outlet patch.

The matrix is always donor-cell upwind. A reconstructed donor value is `phi_donor + increment`; the increment enters the RHS explicitly. Thus:

- Inner owner row: diagonal `max(m, 0)`, neighbour coefficient `min(m, 0)`; reconstruction RHS `-m * increment`.
- Inner neighbour row: opposite flux sign, with the same physical donor and increment.
- Boundary outflow: diagonal `m`, reconstruction RHS `-m * increment`.
- Boundary inflow: RHS `-m * prescribed_value`.

For a rate per unit volume, divide the integrated residual by $V_K$. The default inflow policy samples `FixedValue`, and outflow uses the interior trace. The matrix holds the supplied mass flux fixed, including when the flux provider reads the unknown.

For multiple samples per face, pass a prepared face rule as the third template argument and the second constructor argument of `ConvectionOperator`. Each signed sample rate chooses its own donor. The operator integrates the donor-cell matrix, the explicit increments and the inflow values over the same points. `CentroidIntegration` is the default and selects one centroid evaluation at compile time.

A flux provider can implement `at_point(context, slot)` for inner and boundary faces. The context supplies the point coordinates, owner normal and quadrature weight as `area`. Return the signed mass rate including this weight, just as `operator()(context)` includes the full area at the centroid. A provider with only `operator()` is treated as a face-integrated rate with uniform density of mass flux over the face. Each sample receives its share in proportion to area.

The built-in `make_reconstruction` adapter accepts the point offset and slot. A custom reconstruction used with a prepared rule supplies `interior<Real>(FacePoint<>, from_owner)` and `boundary<Real>(FacePoint<>)`. Use `QuadratureFaceChecks{traces, rule}` for cell limiting with the same set of sample points.

## 2. Objects and dependencies

| Object | Responsibility |
| --- | --- |
| `ConvectionPlan<Exec, Real>` | Validates and borrows device mesh/owned `CellFaces` descriptors, communicator and execution instance. |
| `ConvectionOperator<Exec, Real>` | Adds system, residual or reconstruction-only contributions. Stores the plan by value. |
| `FaceMassFlux{view}` | Reads mass flux by local face ID. The accessible rank-one view must cover `n_faces`; strides are respected. |
| `UniformMassFlux<Real>{value}` | Returns the same signed mass flux on every face. This is not a uniform velocity field. |
| Custom flux callable | Implements `flux(context)` for both inner and boundary contexts. |
| `FixedValueInflow` | Default: samples the provider in a scalar `FixedValue`. |
| `NoReconstruction` | Default: first-order donor-cell values. |
| `Reconstruction` / `make_reconstruction` | Binds face traces and a value pack, then selects the transported component. |
| `AssemblyStatus<Exec>` | Checks the scalar diagnostic group. A [shared status](DIAGNOSTICS.md) that includes this group also works. |

The `krona::transport_scalar_convection` target needs mesh-device, scalar-boundary, reconstruction, fields and MPI support; it does not depend on Trilinos. The `assembly.hpp` helper accepts caller-supplied matrix, vector and assembly plan objects. Link `krona::linalg` explicitly when using KRONA matrices or solving the assembled system. Convection and diffusion keep separate plans: convection does not need diffusion distances or interpolation metrics.

## 3. Prepare the mesh and boundary conditions

The snippets assume active MPI/Kokkos and a prepared host partition `host`. Use one execution instance for inputs, contributions and status.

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
for (std::size_t p = 0; p < host.patches.size(); ++p)
    boundary.set(static_cast<mesh::PatchId>(p), bc::FixedValue<Real>{2});
boundary.set_unlabelled(bc::FixedValue<Real>{2});
boundary.finalize();
```

The plan requires grouped faces, `FaceCells`, `FaceGeometry` and complete owned `CellFaces`. Construction validates geometry/connectivity locally and waits for that validation. It needs neither cell geometry nor auxiliary geometry. Boundary-layout construction and mesh-based reconstruction have their own cell-geometry requirements; the full mesh above satisfies them.

The communicator must describe the same partition; device descriptors contain no rank metadata to verify that agreement. The boundary manager must use the same owner/face-geometry arrays as the plan, not just matching sizes. If the plan includes cell geometry, its cell-centre arrays must also match the boundary geometry.

Assign every labelled patch, including patches empty on this rank, and explicitly handle unlabelled faces when present. Call `finalize()` after assignments. Layout, mesh/auxiliary owners and communicator must outlive their users. Rebuild dependent descriptors after topology, numbering or geometry changes.

A uniform velocity along x can supply mass flux as follows; define the functor outside a function:

```cpp
struct XVelocityFlux {
    Real density = 1, velocity = 3;
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const
    { return density * velocity * c.nx * c.area; }
};
// At the call site:
const auto flux = XVelocityFlux{Real{1}, Real{3}};
```

Inner contexts contain `face`, `owner`, `neighbour`, face position `x/y/z`, unit normal `nx/ny/nz`, `area` and `time`. Boundary callables receive `boundary::FaceContext<Real>`. MPI interface copies must represent the same physical mass flux with their respective normal signs; convection does not reconcile them.

## 4. Matrix-free residual

```cpp
Kokkos::View<Real*, Space> q("q", m.sizes.n_cells);
Kokkos::View<Real*, Space> residual("residual", m.sizes.n_own);
Kokkos::deep_copy(exec, q, Real{2}); // Including real MPI ghosts.
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
convection.add_residual_async(q, residual, boundary, status, flux);
(void)status.check();
```

`q` must cover all real cells, including current MPI ghosts. Output must cover the owned prefix; its tail is untouched. Both may be strided rank-one component views. Input and output storage must not overlap, including partial/strided aliases. The runtime catches an identical starting pointer, not every possible overlap.

The base scheme reads cell-centred scalar values and samples prescribed inflow directly from the boundary conditions. Reconstruction formulas and external gradient or limiter preparation can have their own sample requirements.

## 5. Overlap with halo exchange

Use `add_inner_*_async` and `add_boundary_*_async` to split a full contribution. The inner calls accept a half-open `krona::transport::FaceRange{begin, end}`. With grouped faces, `[0, n_internal_faces)` connects owned cells and `[n_internal_faces, n_inner_faces)` connects owned cells to MPI ghosts. Use `{}` for all inner faces or `{begin, -1}` to select through the last inner face. An empty interval adds nothing.

```cpp
const krona::transport::FaceRange owned_faces{0, m.sizes.n_internal_faces};
const krona::transport::FaceRange interface_faces{m.sizes.n_internal_faces, m.sizes.n_inner_faces};

status.begin_async();
halo_exchange.start();
convection.add_inner_residual_async(q, residual, status, owned_faces, flux, reconstruction);
convection.add_boundary_residual_async(q, residual, boundary, status, flux, reconstruction);
halo_exchange.finish_async();
convection.add_inner_residual_async(q, residual, status, interface_faces, flux, reconstruction);
(void)status.check();
halo_exchange.wait();
```

**The example uses the same execution instance for halo unpacking and convection.** Register and exchange all ghost data read by the selected faces, including gradients or factors required by the reconstruction. The early calls must only read data that are already ready. In particular, a custom stencil on a face between owned cells can still sample ghosts. The base scalar view for a boundary-only residual can be an owned prefix. Its reconstruction and flux providers still need the inputs their formulas read.

The same split is available for system assembly and correction-only updates. Use disjoint inner ranges and submit the physical patches once per contribution. A full call scans each owned cell's face list once. Splitting the inner work scans those lists for each nonempty range.

## 6. Assemble and solve

```cpp
#include <krona/linalg/face_assembly.hpp>
#include <krona/transport/scalar/assembly.hpp>
#include <krona/linalg/solver.hpp>

// Requires an active Tpetra runtime.
linalg::FaceAssemblyPlan<Exec> assembly(host, comm, exec);
linalg::CsrMatrix<SolverReal, Exec> matrix(assembly.pattern());
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution());
const auto target = ts::make_system_view(matrix, rhs, assembly, exec);
Kokkos::deep_copy(exec, target.values, SolverReal{0});
Kokkos::deep_copy(exec, target.rhs, SolverReal{0});

status.begin_async();
convection.add_system_async(target, boundary, status, flux);
// Add diffusion, transient terms and sources to this same initialized target.
(void)status.check();
matrix.commit();
rhs.commit();

linalg::Vector<SolverReal, Exec> x(matrix.distribution());
x.copy_from_component(q, exec); // Copies the owned initial guess and waits.
linalg::SolverOptions options;
options.method = "GMRES";
options.relative_tolerance = 1e-6;
options.preconditioner = "RELAXATION";
linalg::Solver<decltype(matrix)> linear(matrix, options);
const auto solved = linear.solve(rhs, x);
if (solved.converged)
    x.copy_to_component(q, exec); // Owned values only; waits.
// Publish q's MPI ghosts externally before its next spatial use.
```

All contributions are additive: initialize storage once before the batch. The assembly plan must use the convection mesh's **same local cell and face numbering**. Matching sizes alone do not prove this.

`make_system_view()` accepts scalar CSR and a selected diagonal-component slice of BSR. BSR entry positions identify blocks; the selected equation/variable component is updated, not the entire block. Its RHS selects the matching point component. The matrix must share the assembly graph and the RHS must share its distribution. Commit native algebra access before solving.

Without Trilinos, construct a `ts::SystemView{values, rhs, entries}` over existing storage. `values` and `rhs` are writable, accessible rank-one views, possibly strided. RHS extent is exactly `n_own`. The entry map contains:

| Array | Meaning |
| --- | --- |
| `diagonal(cell)` | Native coefficient/block entry for each owned diagonal. |
| `owner_entries(face)` | Owner row → neighbour column, for `face < n_inner_faces`. |
| `neighbour_entries(face)` | Neighbour row → owner column, for `face < n_internal_faces` (owned/owned). |

All entry positions must be valid for `values`; duplicate connecting faces may share an entry. The caller supplies a correct graph/map. Convection does not allocate or reorder it, impose a reference constraint, or test global solvability.

To solve for an update to a known iterate, assemble the matrix with `add_jacobian_async()` and use the residual as the RHS:

```cpp
convection.add_jacobian_async(target, boundary, status, flux, time);
convection.add_residual_async(phi_iterate, target.rhs, boundary, status, flux, reconstruction, inflow, time);
```

The matrix pass keeps the upwind couplings and outflow diagonal. The residual pass supplies the full flux contribution, including prescribed inflow and reconstruction. The same flag is available on the inner and boundary system calls.

## 7. Boundary profiles

Profiles belong to **boundary conditions**. Convection samples them through `FixedValueInflow`; there is no separate convection profile registry.

For a compact array on one patch, register its concrete condition type when creating the manager:

```cpp
using PatchValue = bc::FixedValue<
    Real, boundary::profile::PatchValues<float, Space>>;
bc::Manager<Exec, Real, PatchValue> profiled_boundary(layout);
for (std::size_t p = 0; p < host.patches.size(); ++p)
    profiled_boundary.set(static_cast<mesh::PatchId>(p), bc::FixedValue<Real>{2});
profiled_boundary.set_unlabelled(bc::FixedValue<Real>{2});

const auto range = profiled_boundary.catalog().patches()[0].range;
Kokkos::View<float*, Space> values("patch0", range.end - range.begin);
Kokkos::deep_copy(exec, values, 5.0F);
profiled_boundary.set(0, bc::fixed_value<Real>(
    boundary::profile::patch_values(range, values)));
profiled_boundary.finalize();

status.begin_async();
convection.add_residual_async(q, residual, profiled_boundary, status, flux);
(void)status.check();
```

Entry `k` supplies local face `range.begin + k`. The extent must equal the **local** patch size, including zero on ranks without its faces. This is neither global patch order nor cell/boundary-slot order. Const and strided views work; their scalar type is converted to `Real`. Register each distinct profiled condition type in the manager's template parameters. For unlabelled faces, use `catalog().unlabelled()` and `set_unlabelled()`.

`PatchValues` borrows pointer/stride metadata. Keep its allocation alive and synchronize producers before reads. Updating the values is visible without reassignment; after replacing its pointer/stride, call `set()` and `finalize()` again. A constant or device-callable `provider(context)` can be used instead of `PatchValues`; the same BC/provider interface is described in `BOUNDARY-SCALAR.md`.

Default inflow handling accepts only `FixedValue<Real, Provider>`. A prescribed normal gradient or diffusive flux does not determine a convective inflow value. On actual inward flow, such a condition requires a custom `inflow(context, condition)` callable; otherwise `status.check()` rejects the batch. Outflow and zero mass flux do not sample inflow data. A boundary profile used by both convection and diffusion retains the same physical BC meaning for both.

A custom operator-specific policy can interpret another condition type without a second catalog:

```cpp
struct MyInflow {
    template<class Context, class Condition>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c,
                                           const Condition& condition) const
    {
        if constexpr (bc::is_fixed_value<Condition>)
            return cv::FixedValueInflow{}(c, condition);
        else
            return Real{2} + c.time; // Application's explicit fallback.
    }
};
// At the call site, with ready inputs and an initialized residual.
status.begin_async();
convection.add_residual_async(q, residual, boundary, status, flux,
    cv::NoReconstruction{}, MyInflow{}, Real{0.5});
(void)status.check();
```

The callable must be device-copyable and compile for every condition alternative in that manager. It is evaluated only on inflow faces.

## 8. Reconstruction

Compute inputs and publish all sampled ghosts before submitting convection. In this example `dq` stores the three Cartesian derivatives for every real cell.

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

Use `make_reconstruction(traces, values, component)` to select one variable from a pack. The selected component must match `q` because convection adds its reconstruction increment to the upwind value of `q`.

For TVD or MUSCL, use `LineSides` on inner faces and a one-sided linear trace at outflow. To limit the full increment, prepare factors from both formulas. For this example, size `q` with `boundary.required_field_size()` and fill the physical-face slots before preparing factors. They contribute to the bounds along with the neighbouring cells.

```cpp
fields::FieldStorage<Real, 1, Exec> theta(
    "limiter", static_cast<std::size_t>(m.sizes.n_cells), fields::FieldLocation::Cell, exec);
const auto factors = fields::pack(theta.view());
const auto values = fields::pack(q);
const auto cell_stencil = rec::MeshCellStencil(plan.mesh_view(), plan.connectivity_view());
const auto raw = rec::FaceTraces{
    rec::Trace{rec::LineSides{}, rec::Tvd{slopes}}, linear, stencil};

rec::compute_limiters_async<Real>(exec, values, cell_stencil, rec::FaceChecks{raw}, factors);
// Exchange theta and the slopes before evaluating ghost traces.
const auto limited_tvd = cv::make_reconstruction(rec::limited(raw, factors), values);
```

Pass `limited_tvd` in place of `reconstruction` in the residual call above. For QUICK, bind `Quick{}` to a provider of prepared three-point stencils, and give that provider a value extent covering every index it can read. See [QUICK weights](NUMERICS-RECONSTRUCTION.md#5-prepare-quick-weights) and [custom stencils](NUMERICS-RECONSTRUCTION.md#6-supply-your-own-stencils).

## 9. Reuse a fixed upwind matrix

For deferred reconstruction updates, first assemble the equation with `NoReconstruction`, including prescribed inflow, sources and other fixed terms. Save that **base RHS without reconstruction** and commit the matrix. Each outer iteration updates the reconstruction inputs, restores the saved base RHS and adds the current reconstruction difference:

```cpp
const auto b = Kokkos::subview(rhs.overwrite(exec), Kokkos::ALL(), 0);
Kokkos::deep_copy(exec, b, base_rhs);
status.begin_async();
convection.add_correction_async(b, boundary, status, flux, reconstruction);
(void)status.check();
rhs.commit();
// Solve with the existing committed matrix; publish the updated field externally.
```

This gives the same RHS as full reconstructed assembly with those inputs. It includes inner-face and outflow increments, repeats no prescribed inflow/source contribution and touches no matrix coefficient or revision. Do not accumulate previous iterations' corrections. Rebuild the matrix/base equation if mass flux changes; refresh the base RHS when prescribed inflow or other fixed terms change. Use time and inputs consistent with that base equation. Outer convergence belongs to the application; one linear solve only solves its current frozen system.

## 10. Asynchrony, diagnostics and storage

| Operation | Completion contract |
| --- | --- |
| Plan construction | Blocking local validation; no collective. |
| Operator construction | Copies descriptors; no kernel submission or synchronization. |
| BC `set()` / `finalize()` | Local host metadata/provider validation; no field upload or collective. |
| `status.begin_async()` | Enqueues diagnostic reset; does not clear equation arrays. |
| Full, inner and boundary `add_*_async()` methods | Enqueue local kernels without a fence, halo exchange, collective or algebra commit. |
| `status.check()` | Waits for its execution instance and checks the flags on this rank. |

The first two contribution methods default to `NoReconstruction{}`, `FixedValueInflow{}` and `time = 0`. Pass preceding policy arguments explicitly to supply time. `add_correction_async()` requires a reconstruction and has no inflow argument.

Use `begin_async()` once per local batch and `check()` once after all contributions. An error detected by any rank aborts the MPI job through `mpi::require`. The status and operators must use the same execution instance. Complete producers on other instances before submission and keep borrowed storage valid until consumers finish. The status destructor waits if a batch remains pending. Call `check()` explicitly to validate the batch.

Invalid host contracts use `mpi::require`/`mpi::guarded`. Device diagnostics reject nonfinite mass fluxes, used inflow values, increments and invalid additions. A nonzero flux used in matrix assembly must also stay finite and nonzero when converted to the matrix scalar type. Zero flux skips scalar/reconstruction/inflow evaluation. Failed batches are not rolled back. `scalar::has_local_diffusion_anchor(report)` reads a flag set by diffusion boundary contributions.

Plans/operators allocate no field, graph, matrix or face-work buffers. Row kernels capture only the arrays they use. `SystemView` borrows existing equation storage; `FaceAssemblyPlan` separately owns its shared graph/entry maps. `AssemblyStatus` allocates small diagnostic buffers. `FaceMassFlux` stores its view by value (managed views retain storage); reconstruction packs and `PatchValues` borrow their backing buffers. Custom providers follow the ownership of their members.