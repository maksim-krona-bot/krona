# Scalar boundary conditions

`krona::boundary::scalar` assigns conditions to exterior boundary faces, fills face-value slots in extended scalar fields, and supplies affine value/derivative relations to operators. Link `krona::boundary_scalar_ops` for in-memory conditions or `krona::boundary_scalar` for file input.

The caller supplies exchanged cell values. See [patch managers and projections](boundary.md) for deriving conditions from a shared interface description.

## Contents

- [1. Objects and ownership](#1-objects-and-ownership)
- [2. Quick start](#2-quick-start)
- [3. Field and geometry contracts](#3-field-and-geometry-contracts)
- [4. Conditions and affine relations](#4-conditions-and-affine-relations)
- [5. Profiles](#5-profiles)
- [6. Gradient correction](#6-gradient-correction)
- [7. Face context](#7-face-context)
- [8. Callbacks and custom conditions](#8-callbacks-and-custom-conditions)
- [9. TOML and CSV configuration](#9-toml-and-csv-configuration)
- [10. Completion and errors](#10-completion-and-errors)

## 1. Objects and ownership

| Object | Role |
| --- | --- |
| `BoundaryLayout<Exec, Real>` (`boundary/layout.hpp`) | Owns the host patch catalog, borrows mesh geometry, and holds the execution instance and field sizes. Share one layout across managers on the same mesh. |
| `Manager<Exec, Real, ExtraConditions...>` | Borrows the layout and owns one condition per labelled patch plus an optional unlabelled condition. Never owns a field. |
| `FixedValue`, `NormalGradient`, `FixedFlux` | Built-in conditions; each takes a constant or a per-face provider. |
| `Relation<Real>` | Affine face value and outward normal derivative (no transport coefficient or face area). |
| `Status<Exec>` | Alias for a [diagnostic status](../diagnostics/diagnostics.md) with `boundary::scalar::DiagnosticGroup`. |

Keep the layout and mesh alive while managers use them. Keep fields, provider buffers, gradients, and callback outputs alive until their kernels finish. `profile::patch_values()` borrows its view without copying or owning it.

## 2. Quick start

MPI and Kokkos must be active, and `host_mesh` must have grouped faces. Attach at least `FaceCells | Geometry` to the device mesh.

```cpp
#include <krona/boundary/scalar/manager.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>

namespace bc = krona::boundary;
namespace scalar = bc::scalar;
namespace grad = krona::numerics::gradient;
using Exec = krona::execution::ExecutionSpace;
using Real = krona::ComputeReal;
using Space = typename Exec::memory_space;

Exec exec{};
krona::mesh::device::MeshStorage<Exec> mesh(host_mesh,
    {.data = krona::mesh::device::MeshData::FaceCells |
             krona::mesh::device::MeshData::Geometry}, exec);
bc::BoundaryLayout<Exec, Real> layout(host_mesh, mesh.view(), exec);
scalar::Manager<Exec, Real> boundary(layout);

for (const auto& patch : layout.catalog().patches())
    boundary.set(patch.range.patch_id, scalar::FixedValue<Real>{300});
if (layout.catalog().needs_unlabelled())
    boundary.set_unlabelled(scalar::NormalGradient<Real>{0});
boundary.finalize();

krona::fields::FieldStorage<Real, 1, Exec> temperature(
    "temperature", layout.required_field_size(),
    krona::fields::FieldLocation::CellExtnd, exec);
scalar::Status<Exec> status(exec);

temperature.fill_async(exec, Real{350});
status.begin_async();
boundary.apply_async(temperature.view(), status);
status.check(); // Blocks locally and fails if any kernel flagged an error.
```

Rules to remember:

- Assign every labelled patch, even if it has zero faces on this rank.
- Assign an unlabelled condition whenever `layout.catalog().needs_unlabelled()` is true (checks both local and global mesh counts).
- Call `finalize()` after `set()`, `set_unlabelled()`, or `configure()`. It runs locally on the host and checks completeness, provider metadata, and whether a flux law is needed.
- Changing `time` or updating an already-bound buffer's contents does **not** require re-finalizing. Conditions are copied into submitted kernels, so later changes only affect later launches.

## 3. Field and geometry contracts

Boundary faces occupy `[n_inner_faces, n_faces)` (MPI interface faces are excluded). `BoundaryLayout` validates on construction that every boundary face has an owned owner cell, an outward unit normal, positive area, and positive projected owner-to-face distance `h`.

| Extended field slice | Contents |
| --- | --- |
| `[0, n_own)` | Owned cells |
| `[n_own, n_cells)` | MPI ghost cells |
| `[n_cells, n_cells + n_faces - n_inner_faces)` | Boundary face values (not reflected ghost cells) |

Boundary face `f` writes to index `n_cells + (f - n_inner_faces)`.

- `apply_async(field, status, ...)` takes a writable 1-component `FieldView`.
- `apply_component_async(view, status, ...)` takes a writable rank-1 Kokkos view (strided subviews are supported) with floating-point elements and at least `required_field_size()` entries.

The fill writes only boundary slots and leaves cell values and other components untouched. Computation runs in `Real` and casts to the view's storage type, flagging nonfinite or overflowing results.

## 4. Conditions and affine relations

Let `h = (x_f - x_P) · n > 0`, `t = x_f - x_P - h * n`, and `delta` be the explicit tangential correction. All built-in conditions use:

```text
phi_f = phi_P + h * g_n + delta,   g_n = d(phi)/dn (outward normal)
```

| Condition | Parameter | Face value `phi_f` | Normal derivative `g_n` |
| --- | --- | --- | --- |
| `FixedValue<Real>{v}` | Prescribed value `v` | `v` | `(v - phi_P - delta) / h` |
| `NormalGradient<Real>{g}` | Prescribed derivative `g` | `phi_P + h * g + delta` | `g` |
| `FixedFlux<Real>{q}` | Outward flux density `q` | From `NormalGradient{g_n}` | `law.normal_gradient(context, q)` |

Zero gradient is `NormalGradient<Real>{0}` (with a non-zero correction, `phi_f` can still differ from `phi_P`).

`Relation<Real>` stores both formulas as affine functions of the owner value `phi_P`:

```cpp
phi_f = relation.value_owner * phi_P + relation.value_constant;
g_n   = relation.gradient_owner * phi_P + relation.gradient_constant;
```

Call `relation.face_value(phi_P)` and `relation.normal_gradient(phi_P)` — they skip multiplying when the slope is zero.

If any bound patch uses `FixedFlux` (even a locally empty patch), `apply_*` and `evaluate_async` require a device-callable `law` with `law.normal_gradient(context, flux)`. For isotropic conduction, `q = -k * g_n`, so positive `q` leaves the domain (no face area factor):

```cpp
#include <krona/transport/diffusion/isotropic.hpp>
const auto law = krona::transport::IsotropicDiffusion{
    krona::transport::UniformCoefficient<Real>{Real{2}}};
// FixedFlux<Real>{4} yields g_n = -2.
status.begin_async();
boundary.apply_async(temperature.view(), status, law);
status.check();
```

`FixedValue` filling skips reading the owner value and correction.

### Filling a component from a projected view

Include `<krona/boundary/scalar/fill.hpp>` and use `scalar::fill_component_async(boundary, view, status, law, correction, time)` for a scalar manager or [projected view](boundary.md). A caller with its own diagnostics can supply `<Group, BadRelation, BadOutput>` as the first three template arguments. The caller opens and checks the batch on the boundary execution instance.

The scalar manager checks for a missing flux law on the host, including on ranks with no local faces. A projection selects its concrete conditions during traversal. When a projected `FixedFlux` lacks a law, the fill records a relation error and skips the face. Direct callers of `make_relation` must check `finite(relation)` before using the coefficients.

### Filling a face in a custom operator

Include `<krona/boundary/scalar/face_value.hpp>` to call `fill_face_value<relation_error, output_error>(context, condition, field, law, correction, flags)` in a device kernel. The two template arguments select diagnostic slots in the caller’s group. Supply valid geometry, an owned owner index and enough extended storage. A fixed value samples only the prescribed profile. Other conditions read the owner only when the affine slope requires it. Invalid data or an overflowing conversion leaves the face slot unchanged.

## 5. Profiles

Providers (`boundary/profiles.hpp`) supply the parameter for a built-in condition (scalar or `math::Vector3` for physical boundaries):

| Provider | How it is sampled |
| --- | --- |
| Plain number | Constant across the patch (e.g. `FixedValue<Real>{300}`). |
| `profile::Constant<T>{value}` | Always returns `value`. |
| Device functor / Kokkos lambda | Calls `provider(context)` using position, time, or captured views. |
| `profile::patch_values(range, view)` | Reads `view(context.face - range.begin)` with its stride preserved. |

Factory helpers `fixed_value<Real>(provider)`, `normal_gradient<Real>(provider)`, and `fixed_flux<Real>(provider)` deduce the provider type. Register any extra condition types in `Manager`'s template arguments so dispatch stays one typed kernel per patch (no virtual calls).

Analytic provider example (requires labelled patch `0`):

```cpp
struct TemperatureProfile {
    KOKKOS_INLINE_FUNCTION Real operator()(const bc::FaceContext<Real>& c) const
    { return Real{300} + Real{2} * c.y + Real{5} * c.time; }
};

const auto prescribed = scalar::fixed_value<Real>(TemperatureProfile{});
scalar::Manager<Exec, Real, decltype(prescribed)> profiled(layout);
for (const auto& patch : layout.catalog().patches())
    profiled.set(patch.range.patch_id, scalar::NormalGradient<Real>{0});
if (layout.catalog().needs_unlabelled())
    profiled.set_unlabelled(scalar::NormalGradient<Real>{0});
profiled.set(0, prescribed);
profiled.finalize();

status.begin_async();
profiled.apply_async(temperature.view(), status, scalar::NoFluxLaw{},
                     grad::NoCorrection{}, Real{1.5});
status.check();
```

To read from a per-face array instead:

```cpp
const auto range = layout.catalog().patches()[0].range;
Kokkos::View<Real*, Space> patch_data("wall_temperature", range.end - range.begin);
Kokkos::deep_copy(exec, patch_data, Real{300});
const auto prescribed = scalar::fixed_value<Real>(bc::profile::patch_values(range, patch_data));
```

- `patch_data` must have **exactly** `range.end - range.begin` entries (zero for an empty local patch), matching the bound patch ID and range. Use `layout.catalog().unlabelled()` for unlabelled faces.
- Updating `patch_data` on `exec` requires no rebinding or `finalize()`. Do not alias profile inputs with the output field.
- Custom providers must be device-copyable and may define an optional host `validate<Exec>(PatchRange)` hook.

## 6. Gradient correction

Include `numerics/gradient/correction.hpp`:

```cpp
const auto correction = grad::GradientCorrection{grad::cell_gradients(gx, gy, gz)};
status.begin_async();
boundary.apply_async(temperature.view(), status, law, correction);
status.check();
```

`gx`, `gy`, `gz` are rank-1 views (strided allowed) with at least `n_own` entries, or use `cell_gradients(gradient_field.view(), component)` (`3 * component + axis` layout). The correction computes `delta = t · grad(phi_P)` using owned-cell gradients only. The default is `grad::NoCorrection{}` (`delta = 0`).

Finish gradient kernels before reading them in boundary calls.

## 7. Face context

| Members | Meaning |
| --- | --- |
| `face`, `owner` | Local face index and adjacent owned-cell index |
| `boundary_index`, `extended_index` | `face - n_inner_faces`, and `n_cells + boundary_index` |
| `x, y, z`; `nx, ny, nz` | Face centroid and outward unit normal |
| `distance`; `tx, ty, tz` | Positive normal distance `h` and tangential offset `t` |
| `area`, `time` | Face area and evaluation time (defaults to `0`) |

## 8. Callbacks and custom conditions

| Method | Callback signature and purpose |
| --- | --- |
| `evaluate_async(sink, status, law, correction, time)` | Device `sink(context, Relation<Real>)`; skips faces with nonfinite corrections or relations. Use for implicit assembly or boundary derivatives. |
| `for_each_face_async(sink, time)` | Device `sink(context, condition)`; raw per-face dispatch without relation, law, correction, or status checks. |
| `for_each_patch(visitor)` | Host `visitor(PatchRange, condition)` for each nonempty local patch (including unlabelled). |

All three require `finalize()`, and your callback must compile for every condition type registered in `Manager`. `FixedFlux` only needs a flux law when converting flux to a normal gradient.

Example sink writing outward normal derivatives:

```cpp
struct SaveGradient {
    Kokkos::View<Real*, Space> owner_values, normal_gradient;
    KOKKOS_INLINE_FUNCTION void operator()(const bc::FaceContext<Real>& c,
                                          const scalar::Relation<Real>& r) const {
        const Real owner = r.gradient_owner == Real{0} ? Real{0} : owner_values(c.owner);
        normal_gradient(c.boundary_index) = r.normal_gradient(owner);
    }
};

Kokkos::View<Real*, Space> derivatives("boundary_derivatives",
    host_mesh.n_faces - host_mesh.n_inner_faces);
status.begin_async();
boundary.evaluate_async(SaveGradient{temperature.view().component(0), derivatives}, status, law);
status.check();
```

`Manager` validates the relation, not a custom sink's reads or writes. If multiple faces write to the same owner cell, use atomics or another race-free pattern.

For a custom condition:
- Provide device `operator()(const FaceContext<Real>&, Real increment)` returning `Relation<Real>`, and add the type to `Manager`'s template list.
- Optionally define host `validate<Exec>(PatchRange)`.
- If it needs a flux law, define `make_relation(condition, context, increment, law)` in its namespace (found via ADL) and specialize `scalar::requires_flux_law<YourCondition>`. Make sure it still compiles with `NoFluxLaw` for unassigned patches.

## 9. TOML and CSV configuration

`read_config(path, "temperature", comm)` reads TOML on rank 0, broadcasts it, and parses the selected scalar on every rank. `parse_config(text, "temperature")` parses locally. To load multiple scalars, [read the file once](configuration.md#use-the-built-in-decoders) and call `decode_config(input, field)` for each one.

```toml
[[boundary]]
patch_id = 0
name = "wall"
[boundary.scalar.temperature]
type = "FIXED_VALUE"
value = 300.0

[unlabelled.scalar.temperature]
type = "ZERO_GRADIENT"
```

Use `FIXED_VALUE` with `value`, `NORMAL_GRADIENT` with `gradient`, or `FIXED_FLUX` with `flux`.
`ZERO_GRADIENT` takes no other keys. The decoder checks only the requested scalar.
Quote names containing dots, for example `[boundary.scalar."dye.red"]`, and pass `"dye.red"` as the field name.

- Every labelled mesh patch must appear once with matching `patch_id` and exact `name`. If there are no labelled patches, write `boundary = []`.
- Use `[unlabelled.scalar.<field>]` when the mesh has boundary faces without a label.
- For numeric-only configs, use `Manager(layout, config)` or `configure(config)`, then `finalize()`.

### CSV profiles

Pass a CSV path string instead of a number:

```toml
[[boundary]]
patch_id = 0
name = "inlet"
[boundary.scalar.temperature]
type = "FIXED_VALUE"
value = "profiles/inlet.csv"
```

```csv
y,value
0.0,300.0
1.0,340.0
```

- Relative paths resolve from rank 0's working directory.
- Header must contain `value` and 1–3 of `x`, `y`, `z`. Each active axis needs at least two distinct coordinates, and rows must form a full Cartesian grid.
- KRONA linearly interpolates the table at each local face centroid using only the listed axes. Coordinates do not need to match mesh nodes, but every centroid must lie inside the table bounds.

```cpp
#include <krona/boundary/scalar/config.hpp>
#include <krona/boundary/scalar/tabulated_config.hpp>

const auto config = scalar::read_config("bc.toml", "temperature", comm);
scalar::TabulatedManager<Exec, Real> boundary(layout);
scalar::configure_tabulated(boundary, config, host_mesh, comm);
boundary.finalize();
```

Call `configure_tabulated()` on every rank (including ranks with empty local patches). It owns the sampled device buffers and finishes its uploads before returning. Drain earlier kernels before rebinding conditions.

## 10. Completion and errors

| Operation | Execution / completion |
| --- | --- |
| `BoundaryLayout(...)` | Validates geometry locally with a fence; copies host catalog. |
| `Manager(...)`, `set*()`, `configure()`, `finalize()` | Host only; no kernels, fence, or MPI. |
| `parse_config()` | Local blocking TOML parse. |
| `read_config()` | Collective TOML read and broadcast, then local parse. |
| `configure_tabulated()` | Collective CSV load, local interpolation, and completed device upload. |
| `Status(...)` | Allocates small uninitialized diagnostic buffers. |
| `status.begin_async()` | Queues a reset; requires the previous batch to be checked. |
| `apply_async()`, `apply_component_async()`, `evaluate_async()` | Host checks and kernel submission; no final fence. |
| `for_each_face_async()` | Submits callback kernels without a final fence. |
| `for_each_patch()` | Runs host visitor; does not wait for visitor kernels. |
| `status.check()` | Copies flags and fences the execution instance. Fails via `mpi::require` on local error; no MPI collective. |

Host contract violations fail via `mpi::require` (and unexpected host exceptions go through `mpi::guarded`). Built-in fill and evaluation kernels record nonfinite relations or outputs in `status` and skip the affected face write/callback without rolling back other faces — do not consume a failed batch.

One `Status` can cover multiple submissions on the same execution instance before a single `check()`. Always call `check()` before releasing referenced buffers or finalizing Kokkos; a plain fence does not inspect error flags. `Status` destruction drains an unchecked batch to protect its own buffers, but does not replace `check()`.
