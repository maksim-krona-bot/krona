# Scalar diffusion

`krona::transport::scalar::diffusion` implements finite-volume isotropic diffusion for one scalar on a static 3D mesh. It provides additive matrix assembly, a matrix-free residual and an explicit nonorthogonal correction. Use the [volume source operator](TRANSPORT-SOURCE.md) to add a source to the same RHS or residual.

## Contents

- [1. Equation and signs](#1-equation-and-signs)
- [2. Responsibilities](#2-responsibilities)
- [3. Prepare the mesh and boundary conditions](#3-prepare-the-mesh-and-boundary-conditions)
- [4. Choose the execution path](#4-choose-the-execution-path)
- [5. Coefficients and boundary relations](#5-coefficients-and-boundary-relations)
- [6. Nonorthogonal correction](#6-nonorthogonal-correction)
- [7. Split inner faces for halo overlap](#7-split-inner-faces-for-halo-overlap)
- [8. Diagnostics, ownership and asynchrony](#8-diagnostics-ownership-and-asynchrony)

## 1. Equation and signs

The steady equation is

$$-\nabla\cdot(\Gamma\nabla\phi)=s, \qquad q_n=-\Gamma\nabla\phi\cdot\mathbf n.$$

Here `s` is a source **per unit volume**, and `q_n` is an outward flux **per unit face area**. The operator uses integrated cell equations:

$$A\phi=b,\qquad r=b-A\phi=s_iV_i-\sum_f Q_{i,f}^{\mathrm{out}}.$$

Face areas and source volumes are included once. **Neither assembly nor the residual divides by cell volume.** If an explicit update needs a rate per unit volume, divide the resulting integrated residual by `V_i` in the application.

For an uncorrected inner face, with owner `O`, neighbour `N` and unit normal from `O` to `N`:

$$h=(\mathbf x_N-\mathbf x_O)\cdot\mathbf n>0, \quad a_f=\Gamma_f A_f/h, \quad Q_{O\to N}=a_f(\phi_O-\phi_N).$$

Each owned row receives `+a_f` on its diagonal and `-a_f` in the neighbour column. Its residual receives minus its outward flux. A ghost neighbour contributes a column/input value; its row is assembled on its owning rank.

## 2. Responsibilities

| Object | Purpose |
| --- | --- |
| `diffusion::DiffusionPlan<Exec, Real>` | Validates and borrows mesh geometry/connectivity; retains the execution instance and communicator. No algebra graph. |
| `diffusion::DiffusionOperator<Exec, Real>` | Adds diffusion to supplied system/residual buffers. Stores a copy of the borrowed plan. |
| `linalg::FaceAssemblyPlan<Exec>` | Builds and owns the shared cell-neighbour graph and face-to-native-entry maps. Reuse it across equations. |
| `scalar::SystemView` | Describes writable rank-one coefficient/RHS slices and their matching entry map. |
| `scalar::AssemblyStatus<Exec>` | Collects and checks device errors for one local additive batch. |

`Real` controls diffusion arithmetic; destination views control coefficient/output storage. Field storage, algebra `Scalar` and preconditioner `PrecScalar` are selected separately by the application. Native KRONA CSR/BSR matrices support `float` and `double`, subject to Trilinos instantiation support.

`krona::transport_diffusion` provides the constitutive law and coefficient providers. `krona::transport_scalar_diffusion` adds the mesh operator, scalar boundary conditions and gradient correction. The aggregate target `krona::transport_scalar` provides the scalar operators. Callers that build KRONA matrices and vectors link `krona::linalg` explicitly. The `assembly.hpp` helper opens views from those objects for assembly. Callers can also supply their own `SystemView` or evaluate a matrix-free residual.

## 3. Prepare the mesh and boundary conditions

The examples assume active MPI/Kokkos and an already prepared `mesh::host::MeshPart host`. Algebra examples additionally assume an active Tpetra runtime. No mesh reader is imposed.

```cpp
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/fields/field_storage.hpp>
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
const auto comm = mpi::CommView::world(); // Must match host.
mesh::device::MeshStorage<Exec> device_mesh(
    host, {.data = mesh::device::MeshData::FiniteVolume}, exec);
const auto m = device_mesh.view();

const auto host_conn = mesh::host::build_aux_connectivity(
    host, mesh::AuxConnType::CellFaces);
mesh::device::AuxConnectivityStorage<Exec> conn(host_conn, exec);

td::DiffusionPlan<Exec, Real> plan(
    m, conn.view(), {}, comm, exec); // Compute derived metrics as needed.
td::DiffusionOperator<Exec, Real> diffusion(plan);
ts::AssemblyStatus<Exec> status(exec);

boundary::BoundaryLayout<Exec, Real> boundary_layout(host, m, exec);
bc::Manager<Exec, Real> boundary(boundary_layout);
for (std::size_t p = 0; p < host.patches.size(); ++p)
    boundary.set(static_cast<mesh::PatchId>(p), bc::FixedValue<Real>{300});
boundary.set_unlabelled(bc::NormalGradient<Real>{0});
boundary.finalize();

const auto law = transport::IsotropicDiffusion{
    transport::UniformCoefficient<Real>{2}};
```

This example assigns `phi = 300` on labelled patches and zero normal gradient on unlabelled faces. Assign each patch its intended condition in a real case. Every labelled patch must be assigned, including patches with no faces on this rank; unlabelled faces also need a condition when present. A configured scalar boundary manager can be supplied instead. Call `finalize()` after setting/configuring conditions and again after any assignment changes; the shared layout must outlive the manager.

The boundary manager must reference the same mesh arrays as the diffusion plan. The optional `time` argument defaults to `0` and sets the sampling time for coefficients and boundary conditions.

The plan needs grouped face intervals, `FaceCells`, `FaceGeometry`, `CellGeometry` and complete owned `CellFaces`. The cell centres include real MPI ghosts, and owned volumes must be finite and positive. Match the communicator to the partition described by these borrowed views.

Each derived metric can be cached independently. Pass an empty auxiliary view to compute all of them from the mesh, or attach any combination of `FaceNormalDistance`, `FaceAreaOverNormalDistance`, `FaceInterpolationWeights` and `FaceNonOrthogonalityVector`. The plan checks attached caches against primary geometry. Without a cache, interior kernels derive the same metric from the cell centres, face centroid, normal and area as needed. Both cache and fallback can introduce floating-point rounding. Physical boundary kernels use the geometry computed in the boundary context.

`DiffusionOptions` defaults to `{require_orthogonal = true, orthogonality_tolerance = 1e-6}`. Orthogonality is checked for centre-to-centre inner segments and centre-to-face boundary segments: tangential length must not exceed `tolerance * normal_distance`. Tolerance must be finite and in `[0, 1)`. Setting `require_orthogonal = false` permits skew geometry; **it does not enable a correction**. Attached interpolation weights/nonorthogonality vectors are also checked for consistency. Rebuild/revalidate after changing mesh geometry or numbering.

## 4. Choose the execution path

### Assemble into your own CSR or BSR matrix

`make_system_view()` supports:

| Matrix | Selected scalar slice |
| --- | --- |
| `linalg::CsrMatrix<Scalar, Exec>` | All native scalar entries; `component` must be `0`. |
| `linalg::BsrMatrix<Scalar, Exec>` | Entries `(block, component, component)` and RHS DOFs `cell * block_size + component`. Other block components are untouched. |

**The matrix must share the exact native graph object with `assembly.pattern()`.** An independently rebuilt equivalent graph is rejected. The RHS must share the matrix's exact point-distribution object. The assembly plan must use the diffusion mesh's local cell/face numbering; this semantic agreement is a caller contract.

```cpp
#include <krona/linalg/face_assembly.hpp>
#include <krona/transport/scalar/assembly.hpp>
#include <krona/linalg/solver.hpp>

// Allocate once; the application owns the assembled system and its publication policy.
fields::FieldStorage<StorageReal, 1, Exec> phi(
    "phi", static_cast<std::size_t>(m.sizes.n_cells), fields::FieldLocation::Cell, exec);
phi.fill_async(exec, StorageReal{300});
linalg::FaceAssemblyPlan<Exec> assembly(host, comm, exec);
linalg::CsrMatrix<SolverReal, Exec> matrix(assembly.pattern());
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution());
const auto target = ts::make_system_view(matrix, rhs, assembly, exec);
Kokkos::deep_copy(exec, target.values, SolverReal{0});
Kokkos::deep_copy(exec, target.rhs, SolverReal{0});

status.begin_async();
diffusion.add_system_async(target, boundary, status, law);
(void)status.check();
matrix.commit();
rhs.commit();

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

All contributions are **additive**. Initialize once for a fresh equation, then add all required terms before `check()` and commit. `make_system_view()` opens native read-write access. Use `commit()` on the matrix and RHS after checking diagnostics.

`ts::has_local_diffusion_anchor(status.check())` returns true when a diffusive boundary flux on this rank has a positive owner coefficient. If the caller needs to know whether any rank has an anchor, reduce the flag with `mpi::allreduce<mpi::Reduction::logical_or>` on the solver communicator. Pure steady diffusion with only gradient/flux (Neumann) conditions needs a reference or nullspace treatment. The example assumes suitable Dirichlet/Robin constraints. Each disconnected component must be considered separately when checking solvability. Temporal, reaction or coupled terms may change those conditions.

The example copies the result into the application's owned prefix only on convergence. On nonconvergence it leaves the field unchanged. Ghost and boundary slots are separate: publish them through the halo/boundary pipeline when later consumers need them. Assembling diffusion uses the condition objects directly; the initial field does not need prefilled boundary slots. Reuse the graph, matrix and vectors across solves, and choose explicitly when coefficients/RHS need rebuilding.

For a block system:

```cpp
#include <krona/linalg/bsr_matrix.hpp>

linalg::BsrMatrix<SolverReal, Exec> blocks(assembly.pattern(), 3);
linalg::Vector<SolverReal, Exec> block_rhs(blocks.distribution());
Kokkos::deep_copy(exec, blocks.overwrite_blocks(exec), SolverReal{0});
Kokkos::deep_copy(exec, block_rhs.overwrite(exec), SolverReal{0});
const auto equation = ts::make_system_view(blocks, block_rhs, assembly, exec, 1);

status.begin_async();
diffusion.add_system_async(equation, boundary, status, law);
(void)status.check();
blocks.commit();
block_rhs.commit();
// Only equation/component 1 has been assembled. Fill the other equations before solving.
```

The helper does not create cross-component couplings. To target another equation/variable pair or another backend, construct `SystemView{values, rhs, entries}` directly. Raw Tpetra matrices are not accepted by `make_system_view()`; adapt their storage explicitly if required.

A direct `SystemView` needs writable, accessible, floating-point rank-one Kokkos views, including strided slices. `rhs` must have **exactly** `n_own` entries. The entry-map members are `diagonal` (`n_own`), `owner_entries` (`n_inner_faces`) and `neighbour_entries` (`n_internal_faces`); they index the supplied coefficient slice in native entry order. All mapped positions must exist. A diagonal maps an owned cell; owner/neighbour maps address the respective off-diagonal row/column connection. Repeated connecting faces may map to the same entry and their contributions accumulate.

`FaceAssemblyPlan` omits the original-input permutation. Use native access and entry maps; original-order `set_values*()` is unavailable for this pattern.

### Matrix-free integrated residual

No `FaceAssemblyPlan`, matrix, algebra vector or linear solver is required for this path.

```cpp
// q already contains current owned and real MPI ghost values.
Kokkos::View<Real*, Space> q("q", static_cast<std::size_t>(host.n_cells));
Kokkos::View<Real*, Space> residual("r", static_cast<std::size_t>(host.n_own));
Kokkos::deep_copy(exec, q, Real{300}); // Constant example: no ghost exchange needed.
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
diffusion.add_residual_async(q, residual, boundary, status, law);
(void)status.check();
```

`add_residual_async()` adds `b_boundary - A_diffusion * q` for two-point
diffusion, plus the explicit contribution if a correction is supplied. The
input needs at least `n_cells` entries, including current MPI ghosts.
The output needs at least `n_own` entries. The operator updates the owned
prefix and evaluates boundary fluxes directly from the manager's conditions.

Input, gradients/coefficient buffers and written output must not overlap. In particular, in-place residual evaluation is unsupported; the runtime only detects equal starting pointers, so avoiding offset/strided aliases is also the caller's responsibility.

For a correction equation, assemble the matrix with `add_jacobian_async()` and evaluate the RHS from the known iterate:

```cpp
diffusion.add_jacobian_async(target, boundary, status, law, correction, time);
diffusion.add_residual_async(phi_iterate, target.rhs, boundary, status, law, correction, time);
```

The matrix pass keeps each boundary relation's owner coefficient. The residual pass supplies the affine constant and the explicit nonorthogonal correction. A custom boundary condition may use the supplied correction to calculate its owner coefficient, so the matrix pass still evaluates the boundary relation with that correction. The same flag is available on the inner and boundary system calls.

## 5. Coefficients and boundary relations

Pass `transport::IsotropicDiffusion{provider}`. Although the standalone constitutive law permits zero conductivity in its forward operation, **this spatial diffusion operator requires finite, strictly positive coefficients on every processed inner/boundary face**. Transmissibilities must remain positive and representable in the target scalar type.

| Coefficient provider | Input and requirements |
| --- | --- |
| `UniformCoefficient<Real>{gamma}` | Constant face coefficient; default is `1`. |
| `FaceCoefficient{values}` | Rank-one array indexed by local face ID; at least `n_faces` entries. |
| `InterpolatedCellCoefficient{values}` | Cell coefficients including real ghosts, at least `n_cells` entries. Uses the geometric face weight, supplied by the cache or computed from the projected distances. The default is harmonic. Select `ArithmeticCoefficient` for a weighted arithmetic mean. Boundary faces use the owner coefficient. |
| `OwnerCellCoefficient{values}` | Exterior-only owner extrapolation. This operator rejects it if any inner faces exist. |
| Custom callable | Device-callable `operator()(const Context&) const` returning the face coefficient. Storage/accessibility and parameter validation are the application's responsibility. |

Inner contexts provide `face`, `owner`, `neighbour`, face coordinates `x/y/z`, unit normal `nx/ny/nz`, `distance`, `area`, `time` and `owner_weight`. Orientation stays owner-to-neighbour even while assembling the neighbour row. Boundary contexts are `boundary::FaceContext<Real>`: owner-outward geometry, boundary/extended indices and tangential offset `tx/ty/tz`; they have no `neighbour` member. A custom provider must compile for both context types and produce consistent shared-face values across ranks. The geometry weight can be outside `[0, 1]` on an unusual face whose plane falls outside the cell-centre segment. Built-in cell coefficient interpolation requires the weight to lie in that interval. Custom providers define their own admissible domain.

For example, a spatially varying coefficient needs no coefficient array. Define the provider at namespace scope:

```cpp
struct SpatialCoefficient {
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const
    { return Real{2} + Real{0.1} * Kokkos::sin(c.x); }
};
const auto spatial_law = transport::IsotropicDiffusion{SpatialCoefficient{}};
```

Providers are sampled during each operation, not cached in the plan. Assembly freezes their current values: no derivatives of a nonlinear coefficient model are included. Update coefficients and repeat solves externally for a nonlinear problem. See `TRANSPORT-PROPERTIES.md` for transport-property models and coefficient interpolation formulas.

Boundary handling uses the scalar manager's affine normal-gradient relation. `FixedValue`, `NormalGradient`, `FixedFlux`, their context-dependent profile providers and custom scalar conditions are supported. Profiles are sampled at the current boundary face/time inside the diffusion kernel; no separate boundary-field fill is needed to assemble their contribution. Register each profile condition type in the manager's `CustomConditions` template list, as described in `BOUNDARY-SCALAR.md`. `FixedFlux` specifies outward **flux density**, so positive flux removes the scalar from the domain; the assembler multiplies by area. It uses the same face coefficient for flux conversion and assembly. Every relation must yield finite affine flux coefficients with a nonnegative owner slope. Fixed-value boundaries anchor the solution; prescribed gradients/fluxes contribute only to the RHS.

A custom condition is a device-copyable callable `(boundary::FaceContext<Real>, Real increment) -> bc::Relation<Real>`; add its type to `bc::Manager<Exec, Real, Custom...>`. The gradient portion determines diffusion assembly. It may use `c.time`, supplied through the operation's finite `time` argument. See `BOUNDARY-SCALAR.md` for relation fields and custom-condition examples.

For example, a space/time-dependent Dirichlet condition uses the ordinary scalar profile interface:

```cpp
struct WallValue {
    KOKKOS_INLINE_FUNCTION Real operator()(const krona::boundary::FaceContext<Real>& c) const
    { return Real{300}+Real{2}*c.y+c.time; }
};
const auto wall = bc::fixed_value<Real>(WallValue{});
bc::Manager<Exec, Real, decltype(wall)> profiled(boundary_layout);
for (std::size_t p = 0; p < host.patches.size(); ++p)
    profiled.set(static_cast<mesh::PatchId>(p), wall);
profiled.set_unlabelled(bc::NormalGradient<Real>{0});
profiled.finalize();
// Pass profiled instead of boundary to add_system_async/add_residual_async.
```

## 6. Nonorthogonal correction

To enable corrected diffusion:

1. Construct the plan with `DiffusionOptions{false, 1e-6}` for a nonorthogonal mesh.
2. Supply current gradients for owned **and real ghost** cells.

```cpp
// gx, gy, gz are ready rank-one cell-gradient views, each with n_cells entries.
const auto correction = grad::GradientCorrection{
    grad::cell_gradients(gx, gy, gz)};

status.begin_async();
diffusion.add_system_async(target, boundary, status, law, correction);
// Or: diffusion.add_residual_async(q, residual, boundary, status, law, correction);
(void)status.check();
matrix.commit();
rhs.commit();
```

This example **adds** a corrected contribution; use it instead of an uncorrected assembly, or clear the target before rebuilding. It does not replace an earlier contribution.

`numerics::gradient::GradientCorrection` uses the same geometric owner weight as cell coefficient interpolation. For inner faces, let `d = x_N - x_O` and `h = d · n`.

$$\mathbf T_f=A_f\left(\mathbf n-\mathbf d\,\frac{\mathbf n\cdot\mathbf n}{h}\right),\qquad \mathbf g_f=w\mathbf g_O+(1-w)\mathbf g_N, \qquad Q_{O\to N}=a_f(\phi_O-\phi_N)-\Gamma_f\mathbf T_f\cdot\mathbf g_f.$$

For a unit normal, $\mathbf T_f=A_f(\mathbf n-\mathbf d/h)$.
The gradient contribution is explicit. The inner stencil and built-in
boundary conditions retain the uncorrected matrix. At physical faces the
same provider supplies the tangential reconstruction increment
`(x_face - x_owner - h*n) · gradient_owner` to the boundary relation.

The operator does not calculate gradients, fill boundary samples, exchange halos or run outer iterations. A typical outer iteration publishes field ghosts/boundary samples, computes owned gradients with the gradient module, exchanges gradient ghosts, then assembles the corrected RHS and solves. Initialize gradients before their first use; use consistent corrections when publishing boundary samples and evaluating diffusion. Linear-solver convergence for one frozen gradient does not establish convergence of this outer iteration.

For a fixed matrix, first assemble an uncorrected base system and save its RHS. Each outer iteration restores that base RHS and calls:

```cpp
const auto b = Kokkos::subview(rhs.overwrite(exec), Kokkos::ALL(), 0);
Kokkos::deep_copy(exec, b, base_rhs);
status.begin_async();
diffusion.add_correction_async(b, boundary, status, law, correction);
(void)status.check();
rhs.commit();
// Solve with the existing committed matrix, then update gradients externally.
```

`add_correction_async()` adds the difference between the corrected and
uncorrected diffusion RHS. Restore the base RHS before each pass. Use the
same coefficients, conditions and evaluation time used to assemble the
base system. The correction-only path checks that custom boundary matrix
slopes are independent of the correction. Rebuild the base system if matrix
coefficients change.

`grad::cell_gradients(gx, gy, gz)` borrows rank-one component views, including strided and mixed-precision views. Their common extent must cover all local real cells, including ghosts. For a `3*N` gradient FieldView, use `grad::cell_gradients(field, component)`; it selects `3*component + {0,1,2}`. The same correction object can be passed to the scalar boundary manager.

A custom gradient provider returns three indexable values from `gradients(cell)`. If it exposes `validate<Exec>(count)`, diffusion calls that host validator; otherwise it checks declared `memory_space` and `size()` metadata when available. Providers without metadata retain those caller contracts.

A custom correction supplies `interior(context, tx, ty, tz)` and a boundary-context call operator. It need not store a member named `gradients`. If that member exists, its metadata is validated; otherwise an optional `correction.validate<Exec>(count)` is called. The interior callback receives the geometric owner weight. Use `grad::NoCorrection{}` to run the two-point scheme without projecting gradients.

## 7. Split inner faces for halo overlap

The full `add_system_async()`, `add_residual_async()` and `add_correction_async()` calls run one pass over the owned rows for the inner contributions, followed by the physical boundary patches. For split submission, use the corresponding `add_inner_*_async()` for each selected face range and `add_boundary_*_async()` once for the boundary patches.

An inner `krona::transport::FaceRange{begin, end}` is a half-open interval of local face IDs. `krona::transport::FaceRange{}` covers every inner face, `end = -1` extends to `n_inner_faces`, and `begin == end` selects no faces. Use disjoint ranges when adding contributions to the same target.

| Range | Faces |
|---|---|
| `[0, n_internal_faces)` | Both adjacent cells are owned on this rank. |
| `[n_internal_faces, n_inner_faces)` | The neighbour is an MPI ghost cell. |

For example, use a prepared gradient halo exchanger on the plan's
execution instance. Start with the frozen base RHS and current owned
gradients. Submit interface faces after `finish_async()` queues the ghost
writes.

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

Each submission requires all values actually read by its selected faces, including any inputs read by custom providers. The built-in boundary correction uses the owner gradient. Include the scalar field or a cell coefficient field in the exchange when the chosen operation needs its ghost values. For consumers on a different execution instance, wait for ghost writes before using them.

Both inner submissions traverse the owned cell-to-face lists and filter by face ID before reading a neighbour. Splitting gives MPI an opportunity to progress during the first kernel, at the cost of a second traversal. Contributions are additive, so a split can change floating-point accumulation order.

## 8. Diagnostics, ownership and asynchrony

`AssemblyStatus` owns a small device flag array and a host mirror. Use
one `begin_async()` → contributions → `check()` batch on the same execution
instance. Flags persist across contributions. A kernel error detected by
`check()` aborts the MPI job through `mpi::require`. Diffusion checks
coefficients, boundary relations, corrections and the resulting additions.
Some entries may already have been updated when an error is detected.

`balance(field, boundary, law, source[, correction], time)` is a blocking
collective diagnostic. It returns global `source_integral`,
`outward_boundary_flux` and
`defect = outward_boundary_flux - source_integral`. It sums physical
boundary fluxes and the supplied source density times each owned cell
volume, without assembling an RHS. Use the same law, source, correction
and time as the equation being checked. The source defaults to zero.
The scalar view only needs owned values. The providers must supply any
other data they read. A small defect indicates global conservation.
Examine the per-cell residuals to measure local imbalance.

| Operation | Completion and communication |
| --- | --- |
| `DiffusionPlan` construction | Blocking local geometry validation; no MPI collective. |
| `FaceAssemblyPlan` construction | Blocking and collective; builds numbering, graph and entry maps. |
| `make_system_view()` | Local native access acquisition; may synchronize native host/device data. Does not commit. |
| `AssemblyStatus::begin_async()` | Queues flag reset; no collective. Does not clear equation arrays. |
| Full and split diffusion submissions | Queue local kernels on the supplied execution instance. |
| `AssemblyStatus::check()` | Copies the local flags to host, fences the execution instance and checks the flags. |
| Matrix/vector `commit()` | Completes pending native access on its recorded instance and closes the access batch; no MPI collective. |
| `linalg::Solver::solve(rhs, x)` | Blocking collective linear solve; operates on committed algebra objects. Does not publish application fields. |
| `balance()` | Blocking reductions followed by an MPI all-reduce. |

All ranks participate in collective calls such as `balance()` and `solve()` in the same order, including empty ranks. Order producers and consumers on the plan's execution instance. Synchronize work on other instances before consuming its data. Keep buffers live until queued work completes, and use `check()` explicitly to validate a batch. The destructor only waits for pending work.

Plans/operators store mesh/auxiliary descriptors and a non-owning communicator; they do not allocate field, face-work, matrix or vector arrays. Keep the underlying mesh/auxiliary owners and communicator alive and stable. Host storage must also remain alive when device storage borrows it on CPU. The plan does not require host metadata. Boundary layouts and algebra plans have their own setup requirements; do not replace those with a diffusion plan.

`FaceAssemblyPlan` copies share graph/entry-map allocations. Keep the
matrix, RHS or custom storage backing a `SystemView` alive. Managed views
in coefficient providers retain their allocations. Unmanaged views and
`grad::cell_gradients()` borrow component storage. Field/vector transfers
copy owned values and convert scalar types as needed.