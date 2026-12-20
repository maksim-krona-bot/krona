# Euler transport

`krona::transport::euler` evaluates the inviscid finite-volume residual of the compressible Euler equations on a static 3D mesh. It reconstructs primitive variables, prepares thermodynamics through an EOS, and calls a Riemann solver. It can also assemble a compact Jacobian for conservative increments. Link `krona::transport_euler`. The native BSR adapter requires
Trilinos.

## Contents

- [1. Input and output](#1-input-and-output)
- [2. First-order residual](#2-first-order-residual)
- [3. Configure higher-order reconstruction](#3-configure-higher-order-reconstruction)
- [4. Physical faces and exterior states](#4-physical-faces-and-exterior-states)
- [5. EOS, solvers and fallback behaviour](#5-eos-solvers-and-fallback-behaviour)
- [6. Split calls and range contracts](#6-split-calls-and-range-contracts)
- [7. Compact implicit assembly](#7-compact-implicit-assembly)
- [8. Completion, storage and the next stage](#8-completion-storage-and-the-next-stage)

## 1. Input and output

The component orders are fixed:

| Pack | Components `0 ... 4` |
| --- | --- |
| Primitive input | `p, u, v, w, T` |
| Conservative state | `rho, rho*u, rho*v, rho*w, rho*E` |
| Residual output | Mass, x/y/z momentum, and total energy |

`E = e + |velocity|^2/2` is specific total energy. The operator reconstructs **only `p, u, v, w, T`**. It derives density, specific internal energy and sound speed from the reconstructed `p,T` through the state policy/EOS; those derived quantities need no reconstruction arrays.

The contribution is additive:

$$R_i\mathrel{-}=\sum_{f\in i} A_f\,\widehat F_{i,f}^{\mathrm{out}}.$$

The Riemann solver receives a unit normal and returns flux **per unit area**. Euler multiplies by area once and performs **no volume division**. On an inner face the owner receives `-A*F`, an owned neighbour receives `+A*F`; ghost output rows are never written.

Primitive storage covers owned cells followed by MPI ghosts.
`PreparedExterior` and custom closures require one extra slot per
physical boundary face. Its index is

```cpp
extended_index = n_cells + face - n_inner_faces;
```

These slots hold prepared primitive samples at the physical faces. With `EvaluatedExterior`, a first-order residual needs only owned and MPI ghost values. A gradient, limiter, or custom reconstruction can have its own sample requirements.

Input and output packs each contain five components, with accessible memory and support for strided rank-one views. `fields::pack()` supports mixed scalar types in the readable primitive pack. The writable residual pack uses one floating-point type for all five components and needs space for every owned cell.

Accessed base primitives must have finite positive `p,T`, finite velocity and an admissible finite EOS/conservative state after conversion to computation `Real`. Initialize residuals to finite values before additive contributions. A custom pack supplies `components`, `value_type`, `memory_space`, `size()` and device-callable `(cell, component)` access. For boundary residuals, the output accessor must return a mutable scalar reference for the atomic additions.

## 2. First-order residual

Assume active MPI/Kokkos, a prepared `mesh::host::MeshPart host`, and matching `comm` and `exec`. The example assigns an inlet with outward normal in the negative x direction to patch `0`, a pressure outlet to patch `1`, and slip walls to patch `2`. Use the actual assignments for your mesh.

```cpp
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>
#include <krona/transport/euler/operator.hpp>
#include <krona/boundary/physical/manager.hpp>
#include <krona/thermodynamics/ideal_gas.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/halo/exchange.hpp>

using namespace krona;
namespace eu = transport::euler;
namespace ph = boundary::physical;
namespace rec = numerics::reconstruction;
namespace ri = numerics::riemann;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;

mesh::device::MeshStorage<Exec> mesh(host, {}, exec); // FiniteVolume, including Halo.
const auto m = mesh.view();
const auto host_conn = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellFaces);
mesh::device::AuxConnectivityStorage<Exec> conn(host_conn, exec);
eu::EulerPlan<Exec, Real> plan(host, m, conn.view(), comm, exec);

thermodynamics::IdealGas<Real> gas;
using Model = ph::Compressible<decltype(gas), ph::PerfectGasCharacteristics>;
const boundary::BoundaryLayout<Exec, Real> boundary_layout(host, m, exec);
ph::Manager<Model, Exec, Real> boundary(boundary_layout, Model{gas, {}});
boundary.set(0, ph::TotalConditionsInlet<Real>{110000, 300, {1, 0, 0}});
boundary.set(1, ph::PressureOutlet<Real>{100000, {}});
boundary.set(2, ph::SlipWall<Real>{});
// If unlabelled faces exist, assign them explicitly with set_unlabelled().
boundary.finalize();

const auto cells = static_cast<std::size_t>(m.sizes.n_cells);
fields::FieldStorage<StorageReal, 5, Exec> q(
    "primitive", cells, fields::FieldLocation::Cell, exec);
fields::FieldStorage<AccumulationReal, 5, Exec> r(
    "Euler residual", static_cast<std::size_t>(m.sizes.n_own),
    fields::FieldLocation::OwnCell, exec);
const auto values = fields::pack(q.view());
const auto output = fields::pack(r.view());
// Example finite initial state. Real applications derive owned primitives from their current U.
Kokkos::deep_copy(exec, q.view().component(0), StorageReal{100000});
Kokkos::deep_copy(exec, q.view().component(1), StorageReal{100});
Kokkos::deep_copy(exec, q.view().component(2), StorageReal{0});
Kokkos::deep_copy(exec, q.view().component(3), StorageReal{0});
Kokkos::deep_copy(exec, q.view().component(4), StorageReal{300});

halo::Exchange<StorageReal, Exec> primitive_halo(m, mesh.halo_plan(), comm, 81, exec);
primitive_halo.add_field(q.view());
primitive_halo.prepare();
const rec::StencilData stencil(m);
const auto constant = rec::Trace{rec::CellSides{}, rec::FirstOrder{}};
const auto first_order = eu::Reconstruction{rec::FaceTraces{constant, constant, stencil}, values};
const eu::EulerOperator euler{plan, eu::Thermodynamics{gas}, ri::Hllc<>{}};
eu::AssemblyStatus<Exec> status(exec);

const Real time = 0;
primitive_halo.exchange();
r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_residual_async(first_order, output, boundary, status, eu::EvaluatedExterior<>{}, time);
const auto report = eu::assembly_report(status.check()); // Completes kernels and checks this rank.
```

For separate primitive fields, bind `fields::pack(p.view(), velocity.view(), T.view())`. Bind separate residual fields in conservative order, for example
`fields::pack(mass_residual.view(), momentum_residual.view(), energy_residual.view())`. These packs borrow the data.

Every labelled patch must have a condition, including patches empty on this rank. Unlabelled faces need an explicit condition when present. The manager must use the same mesh arrays and patch IDs/ranges as the plan. Its model must be both compressible and thermal, with thermodynamics consistent with the Euler state policy. The characteristic policy in this example enables total-condition inlets and pressure outlets; see `BOUNDARY-PHYSICAL.md` for their contracts/backflow data.

`EulerPlan` requires grouped `FaceCells`, `CellGeometry`, `FaceGeometry` and complete owned `CellFaces`. It builds a host patch catalog and checks the host and device boundary owners. Each patch already provides a contiguous range of faces. Construction is local and blocking. Preserve topology, local numbering, patch ranges and borrowed geometry. Rebuild the plan after changes.

## 3. Configure higher-order reconstruction

For limited linear reconstruction, allocate `q` in the setup above with `boundary.required_field_size()` and `FieldLocation::CellExtnd` before building its pack and halo exchange. The gradient and limiter stencils use the physical-face slots. Allocate the gradient and factor fields once. This example shares one factor across all five primitive variables.

```cpp
#include <krona/numerics/gradient/gradient_operator.hpp>

fields::FieldStorage<StorageReal, 15, Exec> g(
    "gradient/p_u_v_w_T", cells, fields::FieldLocation::Cell, exec);
fields::FieldStorage<StorageReal, 1, Exec> theta(
    "limiter/shared", cells, fields::FieldLocation::Cell, exec);
numerics::gradient::GradientOperator<Exec> gradient(m, conn.view(), {}, {}, exec);
ph::Status<Exec> boundary_status(exec);
const auto physical = ph::primitive_components(q.view().component(0),
    q.view().component(1), q.view().component(2), q.view().component(3), q.view().component(4));
const auto gradients = rec::gradient_pack(g.view()); // Component 3*c+axis.
const auto cell_stencil = rec::MeshCellStencil(m, conn.view());
const auto linear = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
const auto unlimited = rec::FaceTraces{linear, linear, stencil};
const auto factors = fields::pack(theta.view());
const auto high_order = eu::Reconstruction{rec::limited(unlimited, factors), values};

halo::Exchange<StorageReal, Exec> reconstruction_halo(m, mesh.halo_plan(), comm, 82, exec);
reconstruction_halo.add_field(g.view());
reconstruction_halo.add_field(theta.view());
reconstruction_halo.prepare();

// Repeat after owned primitives change, e.g. at every time-integration stage.
primitive_halo.exchange();
boundary_status.begin_async();
boundary.apply_async(physical, boundary_status, krona::boundary::scalar::NoFluxLaw{}, ph::Corrections<>{}, time);
boundary_status.check();
gradient.apply_async(q.view(), g.view()); // Computes 15 owned derivative components.
rec::compute_limiters_async<Real>(
    exec, values, cell_stencil, rec::FaceChecks{unlimited}, factors,
    rec::BarthJespersen{}, rec::SharedMinimum{});
reconstruction_halo.exchange(); // Gradients and factors for real MPI ghosts.

r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_residual_async(high_order, output, boundary, status, eu::EvaluatedExterior<>{}, time);
const auto high_order_report = eu::assembly_report(status.check());
```

The physical manager and Euler pack borrow the same primitive arrays. For separate fields, `ph::primitive_views(p.view(), velocity.view(), T.view())` creates the manager's named bindings. The gradient input and output use the same storage scalar in this example. The default least-squares method needs a nondegenerate 3D stencil. A different gradient method may require auxiliary metrics from `numerics::gradient::requirements()`.

For independent factors, allocate `theta` with five components and select `rec::Componentwise{}`. Prepare factors with `FaceChecks` on the unlimited traces. `rec::limited(unlimited, factors)` reads those factors when Euler evaluates the traces.

To use TVD between cells and a one-sided linear trace at physical faces, replace the linear reconstruction above with the following. Run it after the primitive halo exchange, boundary preparation and gradient calculation.

```cpp
const auto raw_tvd = rec::FaceTraces{
    rec::Trace{rec::LineSides{}, rec::Tvd{gradients}}, linear, stencil};
rec::compute_limiters_async<Real>(
    exec, values, cell_stencil, rec::FaceChecks{raw_tvd}, factors,
    rec::BarthJespersen{}, rec::SharedMinimum{});
reconstruction_halo.exchange();
const auto tvd = eu::Reconstruction{rec::limited(raw_tvd, factors), values};
```

Pass `tvd` in place of `high_order` to the residual call. The physical-face formula estimates the interior trace. The closure below derives the exterior state. For stencil and limiter inputs, see [Reconstruction](NUMERICS-RECONSTRUCTION.md#3-prepare-and-use-cell-factors).

### Integrate fluxes at multiple face points

The default residual evaluates one Riemann problem at the face centroid. To use Gauss quadrature, link
`krona::face_quadrature`, include `<krona/numerics/face_quadrature.hpp>`, and prepare the rule once from the
grouped host mesh used by the Euler plan.

```cpp
namespace fq = numerics::face_quadrature;
const fq::FaceQuadratureStorage quadrature(fq::build_face_quadrature(host), exec);
const auto rule = quadrature.view(m.geometry);

status.begin_async();
euler.add_residual_async(high_order, output, boundary, status, eu::EvaluatedExterior<>{}, time, {}, rule);
const auto report = eu::assembly_report(status.check());
```

Each point gets its own reconstructed states, thermodynamic evaluation and Riemann flux. The operator
sums the five flux components using the point area weights. On a physical boundary, `EvaluatedExterior`
samples the boundary condition at the same point as the interior reconstruction. Custom reconstructions
used here supply `interior<Real>(FacePoint<>)` and `boundary<Real>(FacePoint<>)` for their high-order traces.
For limited reconstruction, prepare the factors with `rec::QuadratureFaceChecks{unlimited, rule}`.

The rule can also be passed as the final argument to `add_inner_residual_async` or
`add_boundary_residual_async`. The Jacobian continues to use its centroid linearization.

## 4. Physical faces and exterior states

Two states enter the boundary Riemann problem: the reconstructed **interior trace** and a temporary **exterior state**. The exterior state is local to the flux calculation. Physical-face primitive slots hold prepared boundary samples for closures and can also provide gradient or limiter samples.

| Closure | Exterior-state construction |
| --- | --- |
| `PreparedExterior{}` (default residual closure) | Uses stored face primitives for total-condition inlets, supersonic inlets, velocity inlets, pressure outlets and far field. Other conditions use `physical::evaluate_exterior()` with the interior trace. |
| `EvaluatedExterior<>{}` | Calls `physical::evaluate_exterior()` with the reconstructed interior trace. Optional law and correction members supply inputs to custom exterior methods. |
| Custom closure | Device-callable `(context, typed_condition, inside, prepared_face, model) -> flow::Primitive<Real, true>`. Must compile for all manager alternatives and return an admissible exterior state. |

For `PreparedExterior`, allocate the extended primitive field and fill the
face slots with `boundary.apply_async()` on the same execution instance
before adding fluxes. Prescribed inlet and outlet samples can also be
written directly by the application. With `EvaluatedExterior`, fill slots
when another consumer such as a gradient or limiter needs them.

Wall temperature/heat-flux data describe thermal/viscous traces; they do not add conduction to this inviscid operator. Stationary mechanical walls have no inviscid mass/energy flux. If `boundary.apply_async()` must fill a `HeatFluxWall`, supply its thermal flux law there, even though the Euler mechanical mirror bypasses that thermal law. Use the same evaluation time for preparation and residual calls.

## 5. EOS, solvers and fallback behaviour

`Thermodynamics{eos}` checks finite positive `p,T` and finite velocity before building a Riemann state with `riemann::from_pT()`. For `IdealGas`, that helper evaluates only the quantities needed by the flux. A generic EOS supplies host `validate()` and a device `from_pT(p,T)` returning density, pressure, specific internal energy and sound speed.

For an EOS with additional domain limits, pass `Thermodynamics{eos, domain}`. The device-callable `domain(eos, primitive)` screens candidates before Euler calls the EOS. The physical boundary model has its own EOS evaluation and domain checks. A rejection reported through the Euler state policy can trigger trace fallback. A fatal error inside the EOS ends the calculation.

A custom state policy can replace `Thermodynamics`: device-callable `(flow::Primitive<Real, true>) -> riemann::State<Real>`, with optional host `validate()`. Use consistent EOS/energy-reference conventions across this policy, the physical manager and the Riemann solver.

Pass `Rusanov`, `Hll<>`, `Hllc<>` or `Roe{gas.gamma}` to `EulerOperator{plan, state_policy, solver}`; HLLC is the default. Roe additionally requires states compatible with its calorically perfect-gas convention; arbitrary EOS compatibility is not implied. Include the selected solver header. Runtime selection can dispatch a templated launch on the host; each operator/kernel then holds a concrete solver type. Custom solvers follow `(left_state, right_state, unit_normal) -> riemann::Result<Real>` and return flux density, not area-integrated flux. See `NUMERICS-RIEMANN.md`.

Both built-in closures accept profiled physical conditions dispatched by the manager. The evaluated closure samples the condition at the current face and time. The prepared inlet and outlet paths use the published face values. The mechanical wall path samples wall velocity independently of any temperature or heat-flux profile when the provider exposes it.

Custom policies must be device-copyable and return consistent results for fixed inputs. On MPI interfaces, publish every accessed primitive/reconstruction sample and use matching physics parameters; Euler does not reconcile rank-local model/data disagreement.

For each evaluated side:

1. Invalid base cell thermodynamics is an error; reconstruction cannot repair it.
2. An inadmissible reconstructed primitive/EOS state falls back to the **whole base side state**, not selected components. Boundary interior traces have the same fallback.
3. An invalid exterior state is an error. The chosen Riemann solver may separately use its own fallback; a failed result is an error.

`eu::AssemblyStatus::check()` checks the flags on the current rank. If a rank detects an invalid state, flux, Jacobian entry or residual addition, `mpi::require` aborts the MPI job. `eu::assembly_report(status.check())` reads the local reconstruction and Riemann fallback counts. The operator accepts a [diagnostic status](DIAGNOSTICS.md) containing `eu::DiagnosticGroup`. Reduce the counts explicitly for a global report. They count evaluations, so an owned/owned face can contribute from both rows and each side can fall back during reconstruction.

## 6. Split calls and range contracts

```cpp
r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_inner_residual_async(high_order, output, status,
    {0, m.sizes.n_internal_faces}); // Owned/owned faces.
// Complete any remaining producers/exchanges before accessing their data.
euler.add_inner_residual_async(high_order, output, status,
    {m.sizes.n_internal_faces, m.sizes.n_inner_faces}); // MPI interfaces.
euler.add_boundary_residual_async(high_order, output, boundary, status,
    eu::EvaluatedExterior<>{}, time);
(void)status.check();
```

`krona::transport::FaceRange` is half-open; default end `-1` selects all inner faces (owned/owned plus owned/ghost). `krona::numerics::reconstruction::CellRange` is a half-open owned-row interval; default end selects `n_own`. It restricts output rows, not which neighbour/stencil values they may read. Output storage must still cover all owned rows. Unselected output/tail entries are untouched. Split ranges must not overlap unless repeated addition is intended. Readiness must cover the **complete selected reconstruction stencil**, including wider samples; an owned/owned face does not automatically guarantee an entirely owned stencil.

Inner-only validation requires primitive storage for all real cells. `FiniteDifferenceBoundary` and `WallLinearization` follow the closure's face-slot requirements. A custom boundary Jacobian requires extended storage so it can use the prepared face argument. The selected trace's stencil extents set any additional sample requirements. For the built-in mesh providers, fields read on the base cell must cover owned and ghost cells for inner traces, and owned cells for physical traces. Keep custom stencil samples ready and keep all input and output storage disjoint, including strided views. See [stencil extents](NUMERICS-RECONSTRUCTION.md#6-supply-your-own-stencils).

## 7. Compact implicit assembly

Link `krona::linalg` and construct a `linalg::Runtime` on the assembly communicator before building the graph. Use the full Euler residual on the right-hand side and solve for the conservative density increment
$\delta U=(\delta\rho,\delta(\rho u),\delta(\rho v),\delta(\rho w),\delta(\rho E))$.
The matrix methods add the Jacobian of the **outward flux sum**, with sign opposite to the derivative of the residual. Add the physical or pseudo-time diagonal separately when the integration method calls for it.

```cpp
#include <krona/linalg/bsr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/field_transfer.hpp>
#include <krona/transport/block_assembly.hpp>

// Set up once, with the same host cell/face numbering as EulerPlan.
const linalg::FaceAssemblyPlan assembly(host, comm, exec);
linalg::BsrMatrix<SolverReal, Exec> matrix(assembly.pattern(), 5);
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution());

// Repeat after updating the halo and any required reconstruction inputs.
const auto closure = eu::EvaluatedExterior<>{};
const auto inner = eu::FrozenRusanov{gas};
const auto target = krona::transport::make_block_assembly_view(matrix, assembly, exec);
Kokkos::deep_copy(exec, target.blocks, SolverReal{0});
r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_residual_async(first_order, output, boundary, status, closure, time);
euler.add_jacobian_async(target, first_order, boundary, status, inner, closure, time);
(void)status.check();

linalg::copy_from_fields_async(rhs, output, exec);
matrix.commit();
rhs.commit();
```

The same sequence accepts a higher-order reconstruction in both calls. Add a time residual or matrix contribution as needed before committing. The target borrows native blocks addressed as `(entry, equation, variable)`. The adapter checks that the matrix shares the assembly graph and has block width five. The caller keeps the assembly plan's local numbering and halo topology consistent with the Euler plan. Keep input and matrix storage disjoint. An application with another backend may provide `krona::transport::BlockAssemblyView{blocks, entries}` with the same native-row and entry-map contract.

### Inner faces

`FrozenRusanov{eos}` uses cell-centred states. For a unit normal it returns
$D_L = (A_n(U_L)+\lambda I)/2$ and
$D_R = (A_n(U_R)-\lambda I)/2$, where
$A_n = \partial F_n/\partial U$ and $\lambda=\max(|u_{n,L}|+c_L, |u_{n,R}|+c_R)$.
The face speed is recomputed at assembly and held fixed in the derivative. The stencil contains the cell and its face neighbours. Reconstruction and limiter data stay in the full residual.

Supply any device-callable `linearization(left, right, unit_normal)` returning `eu::FaceJacobians<Real>{left_block, right_block}` to replace the inner linearization. Both blocks contain derivatives of the flux density with respect to conservative densities. The assembler multiplies by area. In the owner row, the blocks go to the diagonal and neighbour column with a positive sign. In an owned neighbour row, they go to the owner column and diagonal with a negative sign. Across an MPI interface, each rank writes its owned row. A custom flux linearization must be consistent under reversal of the normal and exchange of the two states.

`add_inner_jacobian_async(target, values, status, inner, faces, cells)` accepts the primitive pack directly and shares the residual's owned-row and inner-face ranges. `add_boundary_jacobian_async(target, reconstruction, boundary, status, closure, time, cells)` adds only physical boundary terms. These calls and the combined `add_jacobian_async` are additive and leave clearing, synchronization and commit to the caller.

### Physical boundaries

Use the same reconstruction, numerical flux, closure and time for the residual and boundary linearization. The default `FiniteDifferenceBoundary` differentiates the complete numerical boundary flux in the five primitive components of the interior trace, then applies the analytic $\partial W_{\mathrm{cell}}/\partial U_{\mathrm{cell}}$ at the owner cell. The reconstruction increment and any prepared face values supplied to the closure are held fixed. A smooth branch uses central differences. A valid one-sided stencil is used when a probe leaves the admissible state or boundary domain. Near a change of characteristic or Riemann branch, the result is a local numerical slope. Probes are evaluated on the same device execution space as the residual.

With `EvaluatedExterior`, the characteristic outlet/inlet and mirror responses to the interior trace are included. Each flux evaluation uses the original condition with the same face context and time. A profile provider should return the same prescribed values throughout these evaluations. With `PreparedExterior`, a published inlet/outlet face state stays fixed throughout the derivative. Use `EvaluatedExterior` for coupled boundary states whose response is needed in the matrix.

The boundary policy is independently replaceable via the final argument of either boundary assembly call. It receives `(context, condition, model, closure, states, state_law, solver)` and returns a `eu::BoundaryJacobian<Real>{block, valid}`. The states include the owner's thermodynamic state, current primitive interior trace and prepared face slot. Return the unit-area derivative by owner conservative density. It is added to the owner diagonal.

`eu::WallLinearization` from `krona/transport/euler/wall_jacobian.hpp` uses a wall pressure derivative for `SYMMETRY` and `SLIP_WALL` with zero normal wall velocity and the standard reflected exterior. Its default `RusanovWallPressure` differentiates the reflected Rusanov flux for an ideal gas. It can be used as an approximate Jacobian with a different flux in the residual. Other boundaries or unsupported states use `FiniteDifferenceBoundary` with the configured flux. Supply `eu::WallLinearization{wall_pressure}` to select another pressure law. The callable receives the interior trace, unit face normal and state law, and returns `eu::WallPressureDerivative<Real>`.

`krona/numerics/riemann/state_jacobians.hpp` provides `physical_flux_jacobian` for Riemann states. Euler's finite-difference boundary policy uses `flow::primitive_from_conservative_jacobian` with a `flow::InternalEnergyState`. The flow Jacobian uses EOS derivatives in density and specific internal energy. `IdealGas` already supplies them. The default boundary policy reads the EOS from `state_law.eos`. State policies without this interface can use a custom boundary derivative. All EOS and boundary domain checks apply to the perturbed states too. See [state transformation Jacobians](FLOW.md#3-state-transformation-jacobians).

## 8. Completion, storage and the next stage

`EulerPlan` inherits from `transport::OperatorPlan`. It owns the host patch catalog and borrows the device mesh, auxiliary arrays and communicator. `EulerOperator` stores the plan, state policy and solver by value. Inner faces gather by owned cell row. Each boundary kernel runs over one patch with one iteration per face and atomically adds to the owner's five residual components or the 25 entries of its diagonal BSR block. Patch launches are ordered on one execution instance. No face-work buffer is allocated.

Boundary additions use the destination scalar precision. When several faces update the same cell within a patch, accumulation order can vary and affect floating-point round-off.

Reconstruction/component packs borrow data pointers; field owners must outlive work. Managed members in custom providers retain their allocations, unmanaged ones borrow. `AssemblyStatus` owns a small device buffer and host mirror. `Real` controls state/flux arithmetic, `Accumulator` defaults to `AccumulationReal` for row sums, and the output pack controls stored residual precision.

| Operation | Completion |
| --- | --- |
| Plan / physical-manager construction | Local and blocking; validates/prepares maps/geometry. No MPI collective. |
| `boundary.apply_async()`, gradient/limiter calls, Euler `add_*_async()` | Queue kernels. Euler performs no reset, fence, MPI/halo exchange or time update. |
| `FaceAssemblyPlan`, BSR construction | Collective and blocking. The native view adapter can synchronize native storage access. |
| `halo.exchange()` | Blocking convenience exchange; explicit ownership remains with the application. |
| `status.begin_async()` | Queues diagnostic reset; does not clear residuals. |
| `status.check()` | Copies diagnostics to host, fences its instance and checks the flags on this rank. |

Use the same execution instance for status and contributions. Order producers/consumers on that instance; synchronize other instances and external MPI before use. Complete valid field/boundary/model setup before submission; a failed batch is not rolled back. A pending status destructor fences but leaves error reporting to `check()`.

After successful completion, a time integrator may update conservative **densities**, for example `U_new = U_old + dt * R / V` for explicit Euler. **Do not add conservative residual components directly to `p,u,v,w,T`.** Recover velocity and specific internal energy from the updated `rho, rho*u, rho*E`, invert the EOS for `p,T`, then repeat primitive publication/boundary/reconstruction preparation for the next stage. Time-step choice, conservative-state admissibility and all updates remain application responsibilities.
