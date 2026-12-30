# Physical boundary conditions

`krona::boundary::physical` evaluates coupled pressure, velocity, and optional temperature conditions on exterior boundary faces. Link `krona::boundary_physical_ops` for in-memory conditions or `krona::boundary_physical` for file input.

It produces two distinct states, each with its own evaluator:

- **Physical face value** (`evaluate_face()`, written by `apply_async()`): the primitive state right on the boundary face centroid (used by gradients and viscous operators). For example, on a stationary isothermal wall, velocity is zero and temperature equals `T_wall`.
- **Inviscid exterior state** (`evaluate_exterior()`): the outside state paired with the interior trace by an inviscid numerical flux (Riemann solver). For a stationary isothermal wall, pressure, temperature, and tangential velocity stay equal to the interior, and normal velocity is reflected.

On open boundaries (inlets, outlets, far field), both evaluators use the same characteristic closure and agree when given the same interior state and parameters.

## Contents

- [1. Objects and ownership](#1-objects-and-ownership)
- [2. Models and mesh contracts](#2-models-and-mesh-contracts)
- [3. Prepare and fill fields](#3-prepare-and-fill-fields)
- [4. Built-in conditions](#4-built-in-conditions)
- [5. Profiles and parameter providers](#5-profiles-and-parameter-providers)
- [6. Corrections and affine helpers](#6-corrections-and-affine-helpers)
- [7. Evaluate states with a manager](#7-evaluate-states-with-a-manager)
- [8. Your own kernel](#8-your-own-kernel)
- [9. A custom coupled condition](#9-a-custom-coupled-condition)
- [10. Configuration](#10-configuration)
- [11. Asynchrony, lifetime and errors](#11-asynchrony-lifetime-and-errors)

## 1. Objects and ownership

The physical manager uses the [shared patch manager](boundary.md) for binding, finalization and traversal. Its model prepares physical conditions. Use a projected view for an equation that derives its patch formulas from these conditions. Keep the physical manager alive for the lifetime of the projection.

| Object | Role |
| --- | --- |
| `BoundaryLayout<Exec, Real>` (`boundary/layout.hpp`) | Owns the host patch catalog and borrows mesh geometry. Share one layout between scalar and physical managers on the same mesh, execution instance, and `Real`. |
| `Manager<Model, Exec, Real, ExtraConditions...>` | Borrows the layout; owns its model and patch conditions. Never owns fields. |
| Numeric conditions (`conditions.hpp`) | Plain structs holding condition parameters and policy flags. |
| `Profiled<Condition, Provider>` (`profiles.hpp`) | Wraps a device-callable provider that builds a numeric condition at `(face, time)`. |
| `PrimitiveViews` (`fields.hpp`) | Non-owning bundle of views for `p`, `(u, v, w)`, and optional `T`. |
| `evaluate_face()` (`evaluate.hpp`) | Computes one physical face value inside a kernel. |
| `evaluate_exterior()` (`inviscid/evaluate.hpp`) | Computes one inviscid exterior state inside a kernel. |
| `Status<Exec>` | Alias for a [diagnostic status](../diagnostics/diagnostics.md) with `boundary::physical::DiagnosticGroup`. |

All evaluators use [`flow::Primitive<Real, Model::thermal>`](../flow/flow.md). `boundary::physical::Vector<Real>` and `Matrix<Real>` are aliases for `math::Vector3<Real>` and `math::Matrix3<Real>`.

To classify walls in a projection, first get the numeric type with `condition_type_t<Condition>`. Then use `is_no_slip_wall<Numeric, Real>` for the three thermal wall types or `is_slip_or_symmetry<Numeric, Real>` for slip walls and symmetry planes. This also works with profiled conditions.

## 2. Models and mesh contracts

| Model | Capabilities |
| --- | --- |
| `Compressible<EOS, Characteristics = NoCharacteristics>` | Thermal primitive states with EOS conversions. Pressure outlets, total-condition inlets, and far-field faces require a compatible `Characteristics` policy. |
| `Incompressible<Material, Thermal = false>` | Prescribed density with an optional temperature equation. Pressure may be gauge pressure. |

On `Compressible`:
- `conservative(state)` converts a primitive state to `flow::Conservative` (`rho`, `rho*u`, `rho*E`) using the EOS energy reference.
- `primitive(conservative, errors)` splits out velocity and kinetic energy before calling `eos.from_rhoe()`. If that split fails, it reports `Error::Interior` to `errors.fail` and skips the EOS call. Discard the returned state on failure. Omitting `errors` selects `diagnostics::AbortErrors`. The EOS retains its own error handling.

Mesh and field rules:
- Use matching host and device meshes with grouped faces and at least `FaceCells | Geometry` attached.
- Boundary faces occupy `[n_inner_faces, n_faces)`; MPI interface faces are excluded. `BoundaryLayout` checks that each boundary face has an owned owner cell, finite geometry, outward unit normal, positive area, and positive projected owner-to-face distance `h`.
- Extended primitive fields store `[0, n_own)` owned cells, `[n_own, n_cells)` MPI ghosts, and `[n_cells, n_cells + n_faces - n_inner_faces)` boundary face values. Face `f` maps to slot `n_cells + f - n_inner_faces`.
- Every bound component must be an accessible, rank-1 floating-point Kokkos view (strided views are supported) with at least `required_field_size()` entries for outputs (or `owned_cells()` for `OwnerReader`). Do not alias writable outputs with concurrently read profile inputs.
- Input primitive states read by `OwnerReader` must have finite pressure and velocity, positive thermal temperature, and positive compressible absolute pressure. Before writing a face, `apply_async()` checks that every output component fits the field's storage type — if any fails, none of that face's components are written. Owned cells, ghosts, and other storage are left untouched.

## 3. Prepare and fill fields

MPI and Kokkos must be active and `host_mesh` prepared:

```cpp
#include <krona/boundary/physical/manager.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/flow/primitive.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/transport/diffusion/isotropic.hpp>

namespace bc = krona::boundary;
namespace ph = bc::physical;
namespace grad = krona::numerics::gradient;
using Exec = krona::execution::ExecutionSpace;
using Real = krona::ComputeReal;
using Storage = krona::StorageReal;
using Space = typename Exec::memory_space;
using Model = ph::Compressible<krona::thermodynamics::IdealGas<Real>,
                               ph::PerfectGasCharacteristics>;
using State = krona::flow::Primitive<Real, Model::thermal>;
```

Create the layout, assign every patch, finalize, and fill extended primitive fields:

```cpp
Exec exec{};
krona::mesh::device::MeshStorage<Exec> mesh(host_mesh,
    {.data = krona::mesh::device::MeshData::FaceCells |
             krona::mesh::device::MeshData::Geometry}, exec);
bc::BoundaryLayout<Exec, Real> layout(host_mesh, mesh.view(), exec);
Model model{};
ph::Manager<Model, Exec, Real> boundary(layout, model);

for (const auto& patch : layout.catalog().patches())
    boundary.set(patch.range.patch_id, ph::Symmetry{});
if (layout.catalog().needs_unlabelled())
    boundary.set_unlabelled(ph::Symmetry{});
boundary.finalize();

const auto count = layout.required_field_size();
krona::fields::FieldStorage<Storage, 1, Exec> pressure(
    "p", count, krona::fields::FieldLocation::CellExtnd, exec);
krona::fields::FieldStorage<Storage, 3, Exec> velocity(
    "u", count, krona::fields::FieldLocation::CellExtnd, exec);
krona::fields::FieldStorage<Storage, 1, Exec> temperature(
    "T", count, krona::fields::FieldLocation::CellExtnd, exec);
pressure.fill_async(exec, Storage{100000});
velocity.fill_async(exec, Storage{0});
temperature.fill_async(exec, Storage{300});

const auto primitive = ph::primitive_views(pressure.view(), velocity.view(), temperature.view());
const auto heat_law = krona::transport::IsotropicDiffusion{
    krona::transport::UniformCoefficient<Real>{Real{2}}};
ph::Status<Exec> status(exec);
status.begin_async();
boundary.apply_async(primitive, status, heat_law);
status.check();
```

Notes:
- There is no default condition: assign every labelled patch (even if empty on this rank) and unlabelled faces whenever `catalog().needs_unlabelled()` is true.
- For a nonthermal model, bind `primitive_views(pressure, velocity)` without temperature. For separate rank-1 arrays, use `primitive_components(p, u, v, w[, T])`.
- `finalize()` runs locally on the host (no kernels, fences, or MPI) and checks completeness, provider metadata, and flux-law requirements. Call it again after `set()`, `set_unlabelled()`, or `configure()`. Updating `time` or the contents of an already-bound buffer does **not** require re-finalizing.

## 4. Built-in conditions

Let `n` be the outward unit normal, `h = (x_f - x_P) · n > 0`, and `delta` be an optional explicit tangential correction.

| Condition | Behavior and requirements |
| --- | --- |
| `Symmetry` | Face velocity projects onto the tangent plane; exterior reflects normal velocity. Face `p` (and thermal `T`) include correction increments. |
| `SlipWall<Real>{velocity}` | Keeps tangential velocity and sets normal velocity from the wall. Exterior reflects velocity relative to the wall. |
| `AdiabaticWall<Real>{velocity}` | No-slip face velocity and zero outward heat flux (`dT/dn = 0` by default, or converted through `law`). |
| `IsothermalWall<Real>{temperature, velocity}` | No-slip velocity and positive face `temperature`. Does not read temperature correction/gradients. |
| `HeatFluxWall<Real>{flux, velocity}` | No-slip velocity and prescribed outward heat-flux density `flux` (no face area factor). Requires a thermal model and a flux law (`q_n = -k * dT/dn`, positive leaving the domain). |
| `VelocityInlet<Real>{velocity, temperature}` | Incompressible only: prescribes full velocity (and thermal `T`); extrapolates `p` with correction. Does not require velocity to point inward. |
| `TotalConditionsInlet<Real>{p0, T0, direction, allow_choking}` | Compressible characteristic inlet with positive `p0`, `T0`, and inward `direction`. |
| `PressureOutlet<Real>{pressure, backflow}` | Prescribed static `pressure` (compressible requires characteristics). Reverse flow follows the explicit `backflow` policy. |
| `SupersonicInlet<Real>{pressure, temperature, velocity, mach, direction}` | Compressible prescribed state. Uses `velocity` when `mach == 0`, or `mach * a * direction` when `mach > 0`. Normal inflow must be strictly supersonic (`u_n < -a`). |
| `SupersonicOutlet{allow_subsonic}` | Compressible outlet that copies the interior state. With default `false`, requires `u_n >= a`. |
| `FarField<Real>{pressure, temperature, velocity, mach, direction}` | Compressible external boundary with ambient static state. Supply Cartesian `velocity` or positive `mach` with nonzero `direction` (direction may be tangent to the face). |

Key rules:
- Wall `velocity` is a physical velocity, not a unit direction.
- Constant `direction` vectors are normalized when passed to `Manager::set*()`; profiled directions are normalized after sampling. If you call `evaluate_face()` or `evaluate_exterior()` directly with a numeric condition, normalize directions yourself.
- On no-slip walls, face pressure extrapolates with its correction, and wall thermal settings affect only the physical face value (the inviscid exterior keeps interior `p` and `T`).
- A custom heat-flux law provides device-callable `normal_gradient(context, flux)` and handles its own coefficient checks.

### Characteristic inlets, outlets, far field, and backflow

`PerfectGasCharacteristics` is a local 1D normal closure for a calorically perfect gas (`u_n ± 2a / (gamma - 1)`). Because it acts only along the face normal, it can reflect oblique waves. Other EOS types need their own policy.

- **`SupersonicOutlet{true}`**: copies the interior state for both subsonic and supersonic outflow. Normal speeds within roundoff of zero are treated as stagnation; reverse flow beyond that tolerance reports a characteristic error.
- **`TotalConditionsInlet`**: combines the outgoing invariant `u_n + 2a / (gamma - 1)` with reservoir entropy and total enthalpy. Rejects supersonic interior inflow and incompatible reservoirs. `allow_choking = true` selects the sonic state when no subsonic solution exists (default is `false`).
- **`PressureOutlet` (compressible)**: extrapolates supersonic outflow (`u_n >= a`). Otherwise applies the characteristic closure and clamps an unreachable low target pressure to the compatible sonic state (updating both speed and pressure). Reverse flow is checked both before and after the closure, with a roundoff band near zero normal velocity scaled by `max(a, |u_x|, |u_y|, |u_z|)`.
- **`FarField`**: selects the regime from the interior normal Mach number:
  - Supersonic outflow (`u_n >= a_i`): returns the interior state.
  - Supersonic inflow (`u_n <= -a_i`): returns the ambient state.
  - Subsonic: combines outgoing `u_i + 2a_i / (gamma - 1)` and incoming `u_inf - 2a_inf / (gamma - 1)`, then takes entropy and tangential velocity from the upstream side (sign of `u_face`) and recovers face pressure.

| `BackflowMode` | Behavior when flow enters through a `PressureOutlet` |
| --- | --- |
| `Reject` (default) | Reports a characteristic error. |
| `TotalConditions` | Compressible only: applies the configured reservoir inlet closure. |
| `DirectionTemperature` | Incompressible only: keeps interior normal speed along the inward `direction`, applies outlet `pressure`, and sets thermal `temperature`. |

## 5. Profiles and parameter providers

Providers from `boundary/profiles.hpp` can be a plain number, `math::Vector3`, `profile::Constant<T>`, a device functor `provider(context)`, or `profile::patch_values(range, view)`. (A raw Kokkos view is not a provider by itself.)

The factory functions below return `Profiled<NumericCondition, Provider>`. Register each distinct returned type once in `Manager`'s template list.

| Factory | Profile-capable parameters |
| --- | --- |
| `slip_wall<Real>(velocity)` | Wall velocity |
| `adiabatic_wall<Real>(velocity = {})` | Wall velocity |
| `isothermal_wall<Real>(temperature, velocity = {})` | Temperature, velocity |
| `heat_flux_wall<Real>(flux, velocity = {})` | Heat flux, velocity |
| `velocity_inlet<Real>(velocity, temperature = {})` | Velocity, thermal temperature |
| `total_conditions_inlet<Real>(p0, T0, direction, allow_choking = false)` | `p0`, `T0`, direction (`allow_choking` is `bool`) |
| `supersonic_inlet<Real>(pressure, temperature, velocity)` | `p`, `T`, Cartesian velocity |
| `supersonic_mach_inlet<Real>(pressure, temperature, mach, direction)` | `p`, `T`, Mach, direction |
| `far_field<Real>(pressure, temperature, velocity)` | Ambient `p`, `T`, Cartesian velocity |
| `far_field_mach<Real>(pressure, temperature, mach, direction)` | Ambient `p`, `T`, Mach, direction |
| `pressure_outlet<Real>(pressure, backflow = {})` | Static pressure, optional profiled backflow |
| `total_backflow<Real>(reservoir)` | Numeric or profiled `TotalConditionsInlet` |
| `directional_backflow<Real>(direction, temperature = {})` | Incompressible direction, thermal temperature |

Analytic provider example (requires labelled patch `0`):

```cpp
struct WallTemperature {
    KOKKOS_INLINE_FUNCTION Real operator()(const bc::FaceContext<Real>& c) const
    { return Real{350} + Real{2} * c.y + Real{5} * c.time; }
};
struct WallVelocity {
    KOKKOS_INLINE_FUNCTION ph::Vector<Real> operator()(const bc::FaceContext<Real>& c) const
    { return {Real{0}, Real{10} * c.time, Real{0}}; }
};

const auto wall = ph::isothermal_wall<Real>(WallTemperature{}, WallVelocity{});
ph::Manager<Model, Exec, Real, decltype(wall)> profiled(layout, model);
for (const auto& patch : layout.catalog().patches())
    profiled.set(patch.range.patch_id, ph::Symmetry{});
if (layout.catalog().needs_unlabelled())
    profiled.set_unlabelled(ph::Symmetry{});
profiled.set(0, wall);
profiled.finalize();

status.begin_async();
profiled.apply_async(primitive, status, heat_law, ph::Corrections<>{}, Real{0.5});
status.check();
```

Per-face array example (replace `wall` above):

```cpp
const auto range = layout.catalog().patches()[0].range;
Kokkos::View<Real*, Space> patch_temperature(
    "wall_temperature", static_cast<std::size_t>(range.end - range.begin));
Kokkos::deep_copy(exec, patch_temperature, Real{350});
const auto wall = ph::isothermal_wall<Real>(bc::profile::patch_values(range, patch_temperature));
```

Rules for `patch_values`:
- Length must **exactly** match `range.end - range.begin` (zero for an empty local patch), and the range/patch ID must match the assigned patch. Use `catalog().unlabelled()` for unlabelled faces.
- Indexed as `context.face - range.begin` (not global face ID or boundary-slot index). Const, strided scalar, and `math::Vector3` views are supported.
- Borrows the view without copying; updating its contents on `exec` needs no rebinding or `finalize()`.
- Custom providers may define an optional host `validate<Exec>(PatchRange)` hook.

Profiled reservoir backflow example:

```cpp
const auto reservoir = ph::total_conditions_inlet<Real>(
    Real{130000}, Real{330}, ph::Vector<Real>{-1, 0, 0});
const auto outlet = ph::pressure_outlet<Real>(
    Real{90000}, ph::total_backflow<Real>(reservoir));
```

Additional helpers:
- `profiled<Condition>(provider)` wraps a provider returning a complete numeric or custom condition of exact type `Condition`.
- `sample_condition(condition, context)` returns the raw numeric condition snapshot (no normalization or validation).
- `condition_type_t<C>` strips the `Profiled` wrapper to expose the underlying condition type.
- Factory wall profiles expose `wall_velocity(context)` so inviscid Euler mirrors do not sample temperature or heat-flux providers.

## 6. Corrections and affine helpers

`Corrections{pressure, velocity, temperature}` carries explicit tangential reconstruction increments (default: `NoCorrection` for `p`/`T`, `ZeroVelocityIncrement` for velocity).

```cpp
const auto temperature_increment = grad::GradientCorrection{grad::cell_gradients(gx, gy, gz)};
const ph::Corrections correction{
    grad::NoCorrection{}, ph::ZeroVelocityIncrement{}, temperature_increment};
status.begin_async();
boundary.apply_async(primitive, status, heat_law, correction);
status.check();
```

`gx`, `gy`, `gz` are accessible rank-1 views with at least `n_own` entries (or use `cell_gradients(field, component)` for `3 * component + axis` layout). Projection is `t · grad(T_P)` where `t = x_f - x_P - h * n`. Combine three scalar corrections into velocity with `VectorCorrection{x, y, z}`. Computing and synchronizing gradients is the caller's responsibility.

Affine helpers in `relations.hpp` (no area factor, allocation, or launch):
- `no_slip_relation(c, wall, increment)` and `slip_relation(c, wall, increment)` return `VelocityRelation<Real>` (with `3 × 3` owner matrices, since slip couples components via `I - n * n^T`).
- `wall_temperature_relation(wall, c, increment, law)` returns `scalar::Relation<Real>`.

## 7. Evaluate states with a manager

- `evaluate_face_async(sink, reader, status, law, correction, time)` computes physical face values (requires a flux law if any bound condition needs one).
- `evaluate_exterior_async(sink, reader, status, law, correction, time)` computes inviscid exterior states (does **not** require a flux law for built-in heat-flux walls; `law` is only forwarded to custom `exterior()` methods).

Both call `reader(context, typed_condition)` and deliver valid results to `sink(context, state)`. Use `OwnerReader{primitive}` to read owner cells, or supply your own reader for reconstructed traces (with an optional host `validate<Exec>(owned_count)`).

```cpp
struct SaveState {
    Kokkos::View<State*, Space> values;

    KOKKOS_INLINE_FUNCTION void operator()(const bc::FaceContext<Real>& c,
                                           const State& state) const {
        values(c.boundary_index) = state;
    }
};

const auto boundary_count = layout.required_field_size() - static_cast<std::size_t>(host_mesh.n_cells);
Kokkos::View<State*, Space> exterior("exterior", boundary_count);
status.begin_async();
boundary.evaluate_exterior_async(SaveState{exterior}, ph::OwnerReader{primitive}, status);
status.check();
```

Validate custom sink buffers yourself. Multiple faces can share one owner cell, so accumulation into owner arrays needs atomics or another race-free pattern.

## 8. Your own kernel

`for_each_face_async(sink, time)` passes `(context, typed_condition)` to a device functor. `for_each_patch(visitor)` passes `(PatchRange, typed_condition)` to a host visitor. Both require `finalize()` and skip empty local patches, with no built-in reader, flux law, or status handling.

```cpp
template<class Reader>
struct BoundaryKernel {
    Model model;
    Reader reader;
    krona::diagnostics::DeviceFlags<ph::DiagnosticGroup> flags;
    Kokkos::View<State*, Space> exterior;

    template<class Condition>
    KOKKOS_INLINE_FUNCTION void operator()(const bc::FaceContext<Real>& c,
                                           const Condition& condition) const {
        bool failed = false; // Thread-local flag.
        const krona::diagnostics::DeviceErrors errors{flags, failed};
        const auto state = ph::evaluate_exterior(
            condition, c, reader(c, condition), model,
            bc::scalar::NoFluxLaw{}, ph::Corrections<>{}, errors);
        if (!failed)
            exterior(c.boundary_index) = state;
    }
};

const auto reader = ph::OwnerReader{primitive};
status.begin_async();
boundary.for_each_face_async(BoundaryKernel<decltype(reader)>{
    model, reader, status.device_flags<ph::DiagnosticGroup>(exec), exterior}, Real{0.5});
status.check();
```

Callbacks must compile for every condition type registered in `Manager`, not just the ones currently bound. If a custom `Model` defines `at(context, condition)`, `Manager` calls it to select a per-face model (matching the global `compressible`/`thermal` flags); custom kernels must do that selection themselves.

## 9. A custom coupled condition

For prescribed data, use providers (Section 5). For a new boundary law, define a struct with device-callable `face(...)` (for physical values), `exterior(...)` (for inviscid states), or both. Each takes `(context, inside, model, law, correction, errors)` and returns a primitive state matching `inside`.

On error, call `errors.fail(ph::Error::..., "message")` and return `inside` (the manager skips the sink for that face). Forward `errors` into any nested `evaluate_face()` / `evaluate_exterior()` calls. If `face()` requires a flux law, specialize `ph::requires_flux_law<YourCondition>` and keep it compilable with `NoFluxLaw`.

Example — no-slip Newton-cooling wall with conductivity `k`, transfer coefficient `H`, ambient temperature `T_inf`, and `alpha = H * h / k`, giving `T_w = (T_P + delta + alpha * T_inf) / (1 + alpha)`:

```cpp
struct ConvectiveWall {
    Real conductivity = 2, transfer = 10, ambient = 290;

    KOKKOS_INLINE_FUNCTION bool valid_parameters() const {
        return conductivity > Real{0} && transfer >= Real{0} && ambient > Real{0} &&
               Kokkos::isfinite(conductivity) && Kokkos::isfinite(transfer) && Kokkos::isfinite(ambient);
    }

    template<class M>
    void validate(const M&) const {
        krona::mpi::require(M::thermal && valid_parameters(),
                            "ConvectiveWall: invalid model or parameters");
    }

    template<class M, class Law, class Correction, class Errors>
    KOKKOS_INLINE_FUNCTION auto face(const bc::FaceContext<Real>& c,
        krona::flow::Primitive<Real, M::thermal> inside, const M& model,
        const Law& law, const Correction& correction, const Errors& errors) const {
        if constexpr (!M::thermal) {
            errors.fail(ph::Error::Unsupported, "ConvectiveWall needs temperature");
            return inside;
        } else {
            if (!valid_parameters()) {
                errors.fail(ph::Error::Relation, "ConvectiveWall: invalid parameters");
                return inside;
            }
            const Real alpha = transfer * c.distance / conductivity;
            const Real delta = static_cast<Real>(correction.temperature(c));
            if (!Kokkos::isfinite(alpha) || !Kokkos::isfinite(delta)) {
                errors.fail(ph::Error::Relation, "ConvectiveWall: invalid relation inputs");
                return inside;
            }
            const Real wall_temperature = (inside.temperature + delta + alpha * ambient) / (Real{1} + alpha);
            return ph::evaluate_face(ph::IsothermalWall<Real>{wall_temperature, {}},
                                     c, inside, model, law, correction, errors);
        }
    }

    template<class M, class Law, class Correction, class Errors>
    KOKKOS_INLINE_FUNCTION auto exterior(const bc::FaceContext<Real>& c,
        krona::flow::Primitive<Real, M::thermal> inside, const M& model,
        const Law& law, const Correction& correction, const Errors& errors) const {
        return ph::evaluate_exterior(ph::AdiabaticWall<Real>{}, c, inside, model, law, correction, errors);
    }
};
```

Register and run it like any other condition (requires labelled patch `0`):

```cpp
ph::Manager<Model, Exec, Real, ConvectiveWall> coupled(layout, model);
for (const auto& patch : layout.catalog().patches())
    coupled.set(patch.range.patch_id, ph::Symmetry{});
if (layout.catalog().needs_unlabelled())
    coupled.set_unlabelled(ph::Symmetry{});
coupled.set(0, ConvectiveWall{});
coupled.finalize();

status.begin_async();
coupled.apply_async(primitive, status, heat_law);
status.check();
```

## 10. Configuration

`read_config(path, comm)` reads TOML on rank 0, broadcasts it, and parses it on every rank. `parse_config(text)` parses locally.

```toml
[[boundary_condition]]
patch_id = 0
name = "wall"
type = "ISOTHERMAL_WALL"
temperature = 350.0
velocity = [0.0, 0.0, 0.0]

[unlabelled]
type = "SYMMETRY"
```

Rules:
- Every labelled mesh patch must appear exactly once with matching `patch_id` and exact `name`. With no labelled patches, write `boundary_condition = []`.
- The `[unlabelled]` table is optional unless the mesh has unlabelled boundary faces.
- Supported types: `SYMMETRY`, `SLIP_WALL`, `ADIABATIC_WALL`, `ISOTHERMAL_WALL`, `HEAT_FLUX_WALL`, `VELOCITY_INLET`, `TOTAL_CONDITIONS_INLET`, `PRESSURE_OUTLET`, `SUPERSONIC_INLET`, `SUPERSONIC_OUTLET`, `FAR_FIELD`.
- Canonical keys: `pressure`, `temperature`, `velocity`, `flux`, `total_pressure`, `total_temperature`, `mach`, `direction`, `allow_choking`, `allow_subsonic`.
- For `SUPERSONIC_INLET` and `FAR_FIELD`, supply either `velocity` (use `[0.0, 0.0, 0.0]` for quiescent flow) **or** positive `mach` with `direction`.
- For `PRESSURE_OUTLET`, the optional `[boundary_condition.backflow]` table accepts `REJECT` (default), `TOTAL_CONDITIONS_INLET`, or `DIRECTION_TEMPERATURE`.
- Legacy aliases still accepted: `WALL_ADIABATIC`, `WALL_ISOTHERMAL`, `OUTLET_BACK_PRESSURE`, `INLET_TOTAL_TP`, `INLET_SUPERSONIC`, `OUTLET_SUPERSONIC`; parameter aliases `T_wall`, `p_back`, `p`, `T`, `p0`, `T0`, `M`. Do not specify a key and its alias together.
- Import metadata (`family`, `source_type`, `global_face_count`) and unrelated scalar tables are ignored. `scalar.temperature` is rejected because it conflicts with the physical temperature channel. Unknown keys and types are rejected.

For numeric-only configs, use `Manager(layout, model, config)` or `configure(config)`, then `finalize()`.

### Tabulated parameters

Any numeric scalar parameter or vector component (including nested `backflow` parameters) can be a CSV path string instead of a number. `allow_choking` and `allow_subsonic` stay booleans. Sampled Mach numbers must all be positive.

```toml
[[boundary_condition]]
patch_id = 0
name = "wall"
type = "ISOTHERMAL_WALL"
temperature = "profiles/wall_temperature.csv"
velocity = [0.0, "profiles/wall_uy.csv", 0.0]
```

Each CSV supplies one scalar: header has `value` and 1–3 of `x`, `y`, `z`, with at least two distinct coordinates per active axis forming a full Cartesian grid. Relative paths resolve from rank 0's working directory. Every local face centroid is linearly interpolated and must fall inside the table bounds.

```cpp
#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/physical/tabulated_config.hpp>

const auto config = ph::read_config("bc.toml", comm);
ph::TabulatedManager<Model, Exec, Real> boundary(layout, model);
ph::configure_tabulated(boundary, config, host_mesh, comm);
boundary.finalize();
```

Call `configure_tabulated()` on every rank (including ranks with empty local patches) with the host mesh used to build `layout`. The manager owns the sampled buffers; drain earlier kernels before rebinding.

### Compressible external flow

```toml
[[boundary_condition]]
patch_id = 4
name = "up"
type = "FAR_FIELD"
pressure = 5585.0
temperature = 107.14285714
mach = 3.0
direction = [1.0, 0.0, 0.0]
```

In C++, use `far_field(pressure, temperature, velocity)` or `far_field_mach(pressure, temperature, mach, direction)`. On far-field faces, the viscous operator uses zero normal derivatives of velocity and temperature while keeping tangential gradients.

### Pressure outlet backflow examples

Each example assumes the outlet's outward normal points along `+x`, so the inward backflow direction is `[-1.0, 0.0, 0.0]`. Adjust ID, name, and direction to match your mesh, and add entries for all other patches.

Compressible outlet with reservoir backflow (requires a characteristic policy):

```toml
[[boundary_condition]]
patch_id = 0
name = "outlet"
type = "PRESSURE_OUTLET"
pressure = 100000.0          # Static outlet pressure [Pa].

[boundary_condition.backflow]
type = "TOTAL_CONDITIONS_INLET"
total_pressure = 120000.0    # Backflow total pressure [Pa].
total_temperature = 330.0    # Backflow total temperature [K].
direction = [-1.0, 0.0, 0.0]
allow_choking = false
```

Incompressible thermal outlet with directed backflow (omit `temperature` for nonthermal models):

```toml
[[boundary_condition]]
patch_id = 0
name = "outlet"
type = "PRESSURE_OUTLET"
pressure = 0.0               # Outlet pressure in solver reference [Pa].

[boundary_condition.backflow]
type = "DIRECTION_TEMPERATURE"
direction = [-1.0, 0.0, 0.0]
temperature = 300.0          # Incoming fluid temperature [K].
```

To forbid reverse flow explicitly (also the default when `backflow` is omitted):

```toml
[boundary_condition.backflow]
type = "REJECT"
```

## 11. Asynchrony, lifetime and errors

| Operation | Execution / completion |
| --- | --- |
| `BoundaryLayout(...)` | Local blocking geometry validation and fence. |
| `Manager(...)`, `set*()`, `configure()`, `finalize()` | Host only; no kernels, fence, or MPI. |
| `parse_config()` | Local blocking TOML parse. |
| `read_config()` | Collective TOML read and broadcast, then local parse. |
| `configure_tabulated()` | Collective CSV load, local interpolation, and completed device upload. |
| Profile factories / field-binding helpers | Build lightweight descriptors; no copies or kernels. |
| `status.begin_async()` | Queues flag reset; requires the previous batch to be checked. |
| `apply_async()`, `evaluate_face_async()`, `evaluate_exterior_async()` | Host checks and kernel launch; no final fence. |
| `for_each_face_async()` | Submits callback kernels without a final fence. |
| `for_each_patch()` | Runs host visitor; does not wait for visitor kernels. |
| `status.check()` | Copies flags and fences locally, failing via `mpi::require` on error (no MPI collective). |

Host contract violations fail via `mpi::require` (unexpected host exceptions go through `mpi::guarded`). Device kernels record invalid parameters, states, compatibility errors, and wall relations in `status` and skip the write/sink for those faces without rolling back other faces — never consume a failed batch.

Notes on error handling and lifetimes:
- EOS, material, and custom policy routines keep their own error behavior; an internal `Kokkos::abort` cannot be caught by `Status`. Direct calls to `evaluate_face()` / `evaluate_exterior()` default to `AbortErrors`.
- One `Status` can cover multiple submissions on the same execution instance before a single `check()`. A plain fence waits for kernels but does not inspect error flags.
- Keep `layout`, `mesh`, and every referenced field, provider, gradient, coefficient, and callback buffer alive until kernels finish. Condition objects are copied into kernels at launch, so later `set()` calls do not affect queued work.
- Destroying `BoundaryLayout` or `Manager` does not fence. Destroying `Status` drains an unchecked batch to protect its own flags, but does not check errors or protect caller-owned buffers.
