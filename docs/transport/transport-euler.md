# Euler transport

`krona::transport::euler` evaluates the inviscid finite-volume residual of the compressible Euler equations on a static 3D mesh. It reconstructs primitive variables, converts them through an EOS, calls a Riemann solver, and optionally assembles a compact 5×5 BSR Jacobian for conservative increments.

Link `krona::transport_euler`. Using the native BSR adapter requires Trilinos (`krona::linalg`).

## Contents

- [1. Variables, signs, and storage](#1-variables-signs-and-storage)
- [2. First-order residual](#2-first-order-residual)
- [3. Higher-order reconstruction and quadrature](#3-higher-order-reconstruction-and-quadrature)
- [4. Physical boundaries and exterior closures](#4-physical-boundaries-and-exterior-closures)
- [5. EOS, Riemann solvers, and fallbacks](#5-eos-riemann-solvers-and-fallbacks)
- [6. Split ranges and halo overlap](#6-split-ranges-and-halo-overlap)
- [7. Compact implicit Jacobian](#7-compact-implicit-jacobian)
- [8. Completion, ownership, and next time stage](#8-completion-ownership-and-next-time-stage)

## 1. Variables, signs, and storage

Component order is fixed:

| Pack | Components `0 … 4` |
| --- | --- |
| Primitive input | `p, u, v, w, T` |
| Conservative state | `rho, rho*u, rho*v, rho*w, rho*E` |
| Residual output | Mass, x/y/z momentum, total energy |

Here `E = e + |u|^2 / 2` is specific total energy. Only `p, u, v, w, T` are reconstructed; density, internal energy, and sound speed are derived from `p, T` by the state law.

Residual contributions are **additive** and **integrated** (no volume division):

$$R_i \mathrel{-}= \sum_{f \in \partial i} A_f\,\widehat F_{i,f}^{\mathrm{out}}.$$

The Riemann solver returns flux per unit area; Euler multiplies by face area once. On an inner face, the owner gets `-A * F` and an owned neighbour gets `+A * F`. Ghost rows are never written.

- Primitive packs cover owned cells + MPI ghosts (`n_cells`).
- Add one slot per physical boundary face (`extended_index = n_cells + face - n_inner_faces`) when using `PreparedExterior`, a gradient/limiter that samples boundary slots, or a custom boundary Jacobian.
- `fields::pack()` supports mixed scalar types on input; the writable residual pack uses one floating-point type across all 5 components and covers `n_own`.
- Initialize residuals to finite values before launching Euler.

## 2. First-order residual

MPI and Kokkos must be active, and `host` must be a prepared mesh partition with grouped faces. This example sets an inlet (patch `0`), pressure outlet (patch `1`), and slip wall (patch `2`).

```cpp
#include <krona/boundary/physical/manager.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/fields/pack.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>
#include <krona/thermodynamics/ideal_gas.hpp>
#include <krona/transport/euler/operator.hpp>

using namespace krona;
namespace eu = transport::euler;
namespace ph = boundary::physical;
namespace rec = numerics::reconstruction;
namespace ri = numerics::riemann;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;

mesh::device::MeshStorage<Exec> mesh(host, {}, exec); // FiniteVolume + Halo.
const auto m = mesh.view();
const auto host_conn = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellFaces);
mesh::device::AuxConnectivityStorage<Exec> conn(host_conn, exec);
eu::EulerPlan<Exec, Real> plan(host, m, conn.view(), comm, exec);

thermodynamics::IdealGas<Real> gas;
using Model = ph::Compressible<decltype(gas), ph::PerfectGasCharacteristics>;
const boundary::BoundaryLayout<Exec, Real> layout(host, m, exec);
ph::Manager<Model, Exec, Real> boundary(layout, Model{gas, {}});
boundary.set(0, ph::TotalConditionsInlet<Real>{110000, 300, {1, 0, 0}});
boundary.set(1, ph::PressureOutlet<Real>{100000, {}});
boundary.set(2, ph::SlipWall<Real>{});
if (layout.catalog().needs_unlabelled())
    boundary.set_unlabelled(ph::SlipWall<Real>{});
boundary.finalize();

fields::FieldStorage<StorageReal, 5, Exec> q(
    "primitive", static_cast<std::size_t>(m.sizes.n_cells), fields::FieldLocation::Cell, exec);
fields::FieldStorage<AccumulationReal, 5, Exec> r(
    "residual", static_cast<std::size_t>(m.sizes.n_own), fields::FieldLocation::OwnCell, exec);
const auto values = fields::pack(q.view());
const auto output = fields::pack(r.view());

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

primitive_halo.exchange();
r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_residual_async(first_order, output, boundary, status, eu::EvaluatedExterior<>{}, Real{0});
const auto report = eu::assembly_report(status.check());
```

For separate fields, bind `fields::pack(p.view(), velocity.view(), T.view())` for primitives and `fields::pack(mass_r.view(), mom_r.view(), energy_r.view())` for residuals.

`EulerPlan` requires grouped faces, `FaceCells`, `CellGeometry`, `FaceGeometry`, and complete owned `CellFaces`. The boundary manager must share the same mesh arrays and patch ranges, and its model must be both compressible and thermal with matching thermodynamics.

## 3. Higher-order reconstruction and quadrature

For limited linear reconstruction, allocate `q` with `boundary.required_field_size()` and `FieldLocation::CellExtnd` so gradients and limiters can read physical-face slots.

```cpp
#include <krona/numerics/gradient/gradient_operator.hpp>

const auto cells = static_cast<std::size_t>(m.sizes.n_cells);
fields::FieldStorage<StorageReal, 15, Exec> g("gradient", cells, fields::FieldLocation::Cell, exec);
fields::FieldStorage<StorageReal, 1, Exec> theta("limiter", cells, fields::FieldLocation::Cell, exec);
numerics::gradient::GradientOperator<Exec> gradient(m, conn.view(), {}, {}, exec);
ph::Status<Exec> boundary_status(exec);

const auto physical = ph::primitive_components(
    q.view().component(0), q.view().component(1), q.view().component(2),
    q.view().component(3), q.view().component(4));
const auto gradients = rec::gradient_pack(g.view()); // 3*c + axis.
const auto cell_stencil = rec::MeshCellStencil(m, conn.view());
const auto linear = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
const auto unlimited = rec::FaceTraces{linear, linear, stencil};
const auto factors = fields::pack(theta.view());
const auto high_order = eu::Reconstruction{rec::limited(unlimited, factors), values};

halo::Exchange<StorageReal, Exec> rec_halo(m, mesh.halo_plan(), comm, 82, exec);
rec_halo.add_field(g.view());
rec_halo.add_field(theta.view());
rec_halo.prepare();

// Per stage, after owned primitives change:
primitive_halo.exchange();
boundary_status.begin_async();
boundary.apply_async(physical, boundary_status, boundary::scalar::NoFluxLaw{}, ph::Corrections<>{}, time);
boundary_status.check();
gradient.apply_async(q.view(), g.view());
rec::compute_limiters_async<Real>(
    exec, values, cell_stencil, rec::FaceChecks{unlimited}, factors,
    rec::BarthJespersen{}, rec::SharedMinimum{});
rec_halo.exchange();

r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_residual_async(high_order, output, boundary, status, eu::EvaluatedExterior<>{}, time);
const auto high_order_report = eu::assembly_report(status.check());
```

Use 5 components in `theta` with `rec::Componentwise{}` for per-variable limiters. For TVD on inner faces and linear one-sided traces on boundaries, build `rec::FaceTraces{rec::Trace{rec::LineSides{}, rec::Tvd{gradients}}, linear, stencil}`. See [NUMERICS-RECONSTRUCTION.md](../numerics/numerics-reconstruction.md).

### Multi-point face quadrature

Link `krona::face_quadrature`, include `<krona/numerics/face_quadrature.hpp>`, and pass the prepared rule as the final argument to `add_residual_async`, `add_inner_residual_async`, or `add_boundary_residual_async`:

```cpp
namespace fq = numerics::face_quadrature;
const fq::FaceQuadratureStorage quadrature(fq::build_face_quadrature(host), exec);
const auto rule = quadrature.view(m.geometry);

status.begin_async();
euler.add_residual_async(high_order, output, boundary, status, eu::EvaluatedExterior<>{}, time, {}, rule);
const auto report = eu::assembly_report(status.check());
```

- Quadrature requires `EvaluatedExterior` or a point-aware custom closure (`PreparedExterior` is rejected at compile time).
- Each point runs its own reconstruction, EOS evaluation, and Riemann flux, weighted by point area.
- Pair with `rec::QuadratureFaceChecks{unlimited, rule}` when computing limiters.
- The Jacobian always uses the face centroid linearization.

## 4. Physical boundaries and exterior closures

Each boundary Riemann problem pairs the reconstructed **interior trace** with a temporary **exterior state** produced by the closure:

| Closure | How it builds the exterior state |
| --- | --- |
| `PreparedExterior` (default) | Reads the stored face slot (`extended_index`) for total-condition/supersonic/velocity inlets, pressure outlets, and far field; calls `physical::evaluate_exterior()` for all other conditions. |
| `EvaluatedExterior<Law, Correction>` | Always calls `physical::evaluate_exterior()` from the interior trace (never reads face slots). |
| Custom closure | Device-callable `(context, condition, inside, prepared_face, model) -> flow::Primitive<Real, true>` compiling for all manager condition types. |

When using `PreparedExterior`, allocate `FieldLocation::CellExtnd` and fill boundary slots with `boundary.apply_async()` at the same `time` before calling Euler. Wall temperature/heat-flux values describe thermal/viscous traces and do not add conduction here (though `boundary.apply_async()` still needs a thermal flux law to fill a `HeatFluxWall`).

## 5. EOS, Riemann solvers, and fallbacks

- **State law:** `Thermodynamics{eos}` validates finite positive `p, T` and finite velocity before calling `riemann::from_pT()`. Pass `Thermodynamics{eos, domain}` if your EOS has narrower admissibility bounds. A custom state law maps `flow::Primitive<Real, true>` to `riemann::State<Real>` with an optional host `validate()`.
- **Riemann solver:** pass `Rusanov`, `Hll<>`, `Hllc<>` (default), or `Roe{gas.gamma}` to `EulerOperator`. Custom solvers follow `(left, right, unit_normal) -> riemann::Result<Real>` and return flux density. See [NUMERICS-RIEMANN.md](../numerics/numerics-riemann.md).
- **Fallback rules:**
  1. An invalid base cell state is a hard error (`BadState`).
  2. An invalid reconstructed trace falls back to the **entire base cell state** and increments `reconstruction_fallbacks`.
  3. An invalid exterior state is a hard error (`BadBoundary`). A failed Riemann result is a hard error (`BadFlux`); solver fallbacks increment `riemann_fallbacks`.
- `eu::assembly_report(status.check())` returns local counts (`reconstruction_fallbacks`, `riemann_fallbacks`). Note that owned–owned faces can be evaluated from both adjacent rows, so reduce counts explicitly if you want global totals.

## 6. Split ranges and halo overlap

```cpp
r.fill_async(exec, AccumulationReal{0});
status.begin_async();
euler.add_inner_residual_async(high_order, output, status, {0, m.sizes.n_internal_faces});
// Wait for ghost producers / halo exchange before interface faces.
euler.add_inner_residual_async(high_order, output, status, {m.sizes.n_internal_faces, m.sizes.n_inner_faces});
euler.add_boundary_residual_async(high_order, output, boundary, status, eu::EvaluatedExterior<>{}, time);
(void)status.check();
```

- `transport::FaceRange{begin, end}` is half-open; `end = -1` extends to `n_inner_faces`.
- `numerics::reconstruction::CellRange{begin, end}` is a half-open owned-row interval (`end = max` selects `n_own`). It filters **which rows are written**, not which stencil cells may be read.
- Input packs and reconstruction inputs must not alias `output` (runtime checks catch equal starting pointers).

## 7. Compact implicit Jacobian

The Jacobian methods assemble the derivative of the **outward flux sum** (opposite sign to $\partial R / \partial U$) into 5×5 BSR blocks for conservative increments $\delta U = (\delta\rho, \delta(\rho u), \delta(\rho v), \delta(\rho w), \delta(\rho E))$. Add physical or pseudo-time diagonals separately.

```cpp
#include <krona/linalg/bsr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/field_transfer.hpp>
#include <krona/transport/assembly/adapter.hpp>

const linalg::FaceAssemblyPlan assembly(host, comm, exec);
linalg::BsrMatrix<SolverReal, Exec> matrix(assembly.pattern(), 5);
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution());

const auto closure = eu::EvaluatedExterior<>{};
const auto inner = eu::FrozenRusanov{gas};
const auto target = transport::assembly::make_block_view(matrix, assembly, exec);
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

`target` must share `assembly.pattern()` and expose a 5×5 block. Use [`subblock<5>`](transport-assembly.md) for a larger system. Custom backends can pass `transport::assembly::BlockView{blocks, entries}`. All Jacobian methods are additive and never clear blocks.

### Inner faces

- `FrozenRusanov{eos}` computes $D_L = (A_n(U_L) + \lambda I)/2$ and $D_R = (A_n(U_R) - \lambda I)/2$ from cell-centre states with frozen wave speed $\lambda = \max(|u_{n,L}|+c_L, |u_{n,R}|+c_R)$.
- Custom inner linearizations take `(left, right, unit_normal)` and return `eu::FaceJacobians<Real>{left_block, right_block}`. They must stay consistent under normal reversal and state swap.
- Use `add_inner_jacobian_async(target, values, status, inner, faces, cells)` to assemble only inner faces (takes the primitive pack directly).

### Physical boundaries

- Default `FiniteDifferenceBoundary` differentiates the full boundary flux with respect to the interior trace primitives (central differences, falling back to one-sided near domain edges) and multiplies by analytic $\partial W_{\mathrm{cell}}/\partial U_{\mathrm{cell}}$ using `state_law.eos`.
- `EvaluatedExterior` includes the coupled boundary response in the derivative; `PreparedExterior` holds stored face slots fixed.
- `WallLinearization{wall_pressure}` (in `<krona/transport/euler/wall_jacobian.hpp>`) uses an analytic pressure derivative for stationary `SlipWall` and `Symmetry` boundaries (defaulting to `RusanovWallPressure` for ideal gas) and falls back to `FiniteDifferenceBoundary` elsewhere.
- Custom boundary linearizations take `(context, condition, model, closure, states, state_law, solver)` and return `eu::BoundaryJacobian<Real>{block, valid}`.
- Use `add_boundary_jacobian_async()` to assemble only boundary blocks.

See [FLOW.md](../flow/flow.md#3-state-transformation-jacobians) for `primitive_from_conservative_jacobian()` and `NUMERICS-RIEMANN.md` for `physical_flux_jacobian()`.

## 8. Completion, ownership, and next time stage

`EulerPlan` owns the host patch catalog and borrows mesh/auxiliary views and the communicator. `EulerOperator` stores the plan, state law, and solver by value, and allocates no face-work buffers. Inner kernels gather per owned row; boundary kernels run one launch per nonempty patch with atomic additions into owner rows/blocks.

| Operation | Execution / completion |
| --- | --- |
| `EulerPlan(...)`, `ph::Manager(...)` | Blocking local validation; no MPI collective. |
| `boundary.apply_async()`, gradients/limiters, `add_*_async()` | Queue kernels; no reset, fence, halo exchange, or commit. |
| `FaceAssemblyPlan(...)`, `BsrMatrix(...)` | Blocking collective setup. |
| `status.begin_async()` | Queues diagnostic reset; does not clear residuals. |
| `status.check()` | Copies flags, fences `exec`, and aborts via `mpi::require` on error. |

Wrap contributions in one `begin_async()` → `add_*_async()` → `check()` batch on the same execution instance. Failed batches are not rolled back, and `Status` destruction waits for pending work without replacing `check()`.

**Advancing the state:** apply the residual to **conservative densities** `U` (e.g. `U_new = U_old + dt * R / V` for explicit Euler) — never add `R` directly to `p, u, v, w, T`. Recover `u` and `e` from `U_new`, invert the EOS for `p, T`, then re-run halo exchange, boundary preparation, and reconstruction before the next stage.
