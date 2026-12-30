# Transport properties and isotropic diffusion

This guide covers two header-only modules:

- `transport/properties` (CMake target `krona::transport_properties`): evaluates dynamic viscosity and thermal conductivity at a local state.
- `transport/diffusion/isotropic.hpp` (CMake target `krona::transport_diffusion`): provides face diffusion coefficients and the scalar law linking a normal gradient to a diffusive flux.

Neither module assembles a mesh operator, exchanges halos, or owns field arrays.

```cpp
#include <krona/transport/properties/properties.hpp>
#include <krona/transport/diffusion/isotropic.hpp>
namespace props = krona::transport::properties;
namespace tr = krona::transport;
```

## Contents

- [1. Evaluate transport properties](#1-evaluate-transport-properties)
- [2. Supplied property models](#2-supplied-property-models)
- [3. Add a custom property model](#3-add-a-custom-property-model)
- [4. Isotropic diffusion law](#4-isotropic-diffusion-law)
- [5. Coefficient providers](#5-coefficient-providers)
- [6. Evaluate conductivity directly at a face](#6-evaluate-conductivity-directly-at-a-face)
- [7. Ownership and execution](#7-ownership-and-execution)

## 1. Evaluate transport properties

`TransportProperties<Viscosity, Conductivity>` stores both policies by value. It evaluates viscosity once, passes that value to the conductivity policy, and returns `Coefficients<Real>`:

| Member | Meaning | SI units |
|---|---|---|
| `dynamic_viscosity` | Dynamic viscosity `mu` (not kinematic `mu / rho`) | Pa·s |
| `thermal_conductivity` | Thermal conductivity `lambda` | W/(m·K) |

`Coefficients::valid()` returns `true` when both values are finite and nonnegative (zero is allowed). Evaluation does not call `valid()` for you, and the module does no unit conversion. Each policy reads only the fields it needs from `state`.

```cpp
struct TemperatureState { double temperature; };

const auto model = props::TransportProperties{
    props::SutherlandViscosity{1.716e-5, 273.15, 110.4},
    props::ConstantPrandtl{0.72, props::ConstantHeatCapacity{1005.0}}};
model.validate();

const auto coefficients = model.evaluate<double>(TemperatureState{300.0});
krona::mpi::require(coefficients.valid(), "Invalid transport properties");
```

Notes:
- Call `validate()` on the host before using the model in kernels, and again after changing parameters. Construction does not validate parameters.
- `validate()` is `noexcept`: built-in checks call `mpi::require`, and exceptions from optional custom validators are converted to `mpi::fatal` via `mpi::guarded`.
- `model.evaluate<Real>(state)` picks the arithmetic and return type explicitly. `model(state)` always uses `ComputeReal`. Built-in parameter types default to `ComputeReal` and can be deduced from constructor arguments.

Evaluating over a rank-1 `temperature` view with `count` entries:

```cpp
using Exec = krona::execution::ExecutionSpace;
using Real = krona::ComputeReal;
using Space = typename Exec::memory_space;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

Exec exec{};
Kokkos::View<props::Coefficients<Real>*, Space> values("properties", count);
Kokkos::parallel_for("properties/evaluate", Policy(exec, 0, count),
    KOKKOS_LAMBDA(std::size_t i) {
        values(i) = model.template evaluate<Real>(
            TemperatureState{static_cast<double>(temperature(i))});
    });
exec.fence("properties ready");

const auto observed = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
for (std::size_t i = 0; i < count; ++i)
    krona::mpi::require(observed(i).valid(), "Invalid transport properties");
```

## 2. Supplied property models

| Policy | Formula / state read | Host `validate()` checks |
|---|---|---|
| `ConstantViscosity{mu}` | Returns `mu`; ignores `state` | Finite `mu >= 0` |
| `SutherlandViscosity{mu_ref, T_ref, S}` | Reads `state.temperature`; formula below | Finite `mu_ref > 0`, `T_ref > 0`, `S >= 0` |
| `ConstantConductivity{lambda}` | Returns `lambda`; ignores `state` and `mu` | Finite `lambda >= 0` |
| `ConstantHeatCapacity{cp}` | Returns `cp` (J/(kg·K) in SI); ignores `state` | Finite `cp > 0` |
| `ConstantPrandtl{Pr, heat_capacity}` | `lambda = mu * heat_capacity.evaluate<Real>(state) / Pr` | Finite `Pr > 0`, plus `heat_capacity.validate()` if present |

Sutherland's law:

$$\mu(T)=\mu_{\rm ref}\left(\frac{T}{T_{\rm ref}}\right)^{3/2} \frac{T_{\rm ref}+S}{T+S}.$$

The implementation writes this as `mu_ref * sqrt(T / T_ref) * (1 + S / T_ref) / (1 + S / T)` to avoid computing `T^(3/2)` directly. Temperature must be absolute; nonfinite or nonpositive `T` returns `NaN` with no clipping or fit-range check.

`ConstantPrandtl` evaluates `heat_capacity` once and returns `NaN` if `cp` is nonfinite or nonpositive, even when `mu == 0`.

### Using an EOS

Any thermodynamic state with the required members can be passed directly. The property model does not store or query an EOS. For a validated `IdealGas` named `gas`:

```cpp
const auto gas_model = props::TransportProperties{
    props::SutherlandViscosity{1.716e-5, 273.15, 110.4},
    props::ConstantPrandtl{0.72, props::ConstantHeatCapacity{gas.cp()}}};
gas_model.validate();

const auto thermo_state = gas.from_pT(101325.0, 300.0);
const auto gas_coefficients = gas_model.evaluate<double>(thermo_state);
```

`ConstantHeatCapacity{gas.cp()}` copies the value at construction time; changing `gas` later does not update `gas_model`.

## 3. Add a custom property model

No base class or registration is needed. Provide a device-copyable struct with these `const` methods marked `KOKKOS_INLINE_FUNCTION`:

| Role | Required signature |
|---|---|
| Viscosity | `template<class Real, class State> Real evaluate(const State&) const` |
| Conductivity | `template<class Real, class State> Real evaluate(const State&, Real viscosity) const` |
| Heat capacity (for `ConstantPrandtl`) | `template<class Real, class State> Real evaluate(const State&) const` |

Host `void validate() const` is optional; `TransportProperties::validate()` calls it if present. Return `NaN` on runtime domain errors so callers catch them via `Coefficients::valid()`.

Example — linear temperature-dependent heat capacity combined with built-in models:

```cpp
struct LinearHeatCapacity {
    template<class Real, class State>
    KOKKOS_INLINE_FUNCTION Real evaluate(const State& state) const
    {
        const Real T = static_cast<Real>(state.temperature);
        if (!Kokkos::isfinite(T) || !(T > Real{0}))
            return Kokkos::quiet_NaN_v<Real>;
        return Real{1000} + static_cast<Real>(0.1) * (T - Real{300});
    }
};

const auto custom_model = props::TransportProperties{
    props::SutherlandViscosity{1.716e-5, 273.15, 110.4},
    props::ConstantPrandtl{0.72, LinearHeatCapacity{}}};
custom_model.validate(); // LinearHeatCapacity has no parameters to validate.
```

## 4. Isotropic diffusion law

`IsotropicDiffusion<Coefficient>` wraps a callable `coefficient(context)` and implements:

$$q_n=-\Gamma\frac{\partial\phi}{\partial n}.$$

On a boundary, use the outward normal: positive `q_n` leaves the domain (so heat entering a domain has negative outward flux). Both flux and gradient are per unit area — no face area factor is included.

```cpp
struct EmptyContext {};
const EmptyContext context;
const auto law = tr::IsotropicDiffusion{tr::UniformCoefficient{2.0}};

const double flux = law.outward_flux(context, 3.0);         // -2 * 3 = -6
const double gradient = law.normal_gradient(context, -6.0); // -(-6) / 2 = 3
```

- `outward_flux(context, gradient)` expects finite `Gamma >= 0`.
- `normal_gradient(context, flux)` divides by `Gamma`, so it expects finite `Gamma > 0`.
- Both checks use `KOKKOS_ASSERT` (which may be disabled in Release builds), and the law has no `validate()` method or status flag. Validate coefficients before use; the law does not validate the flux or gradient arguments either.
- Arithmetic uses the common type of `coefficient(context)` and the flux/gradient argument.

## 5. Coefficient providers

| Provider | What it reads / context needed |
|---|---|
| `UniformCoefficient{value}` | Returns `value` for any context (default `1`). No validation. |
| `FaceCoefficient{view}` | Reads `view(context.face)` from a rank-1 view. |
| `OwnerCellCoefficient{view}` | Reads `view(context.owner)` on an exterior face. Asserts `neighbour < 0` if `context` has a `neighbour` member. |
| `InterpolatedCellCoefficient{view}` | Harmonic interpolation on interior faces (when `neighbour` and `owner_weight` exist and `neighbour >= 0`); owner value on exterior faces. |
| `InterpolatedCellCoefficient{view, ArithmeticCoefficient{}}` | Same as above, using arithmetic interpolation. |

The providers above accept rank-1 Kokkos views (including strided subviews) and do not check array extents or exchange ghosts. `InterpolatedCellCoefficient` computes in the common type of the view scalar and `context.distance`.

For a field with boundary values, include `<krona/transport/diffusion/extended_coefficient.hpp>` and pass `ExtendedCoefficient{values, n_cells, n_inner_faces}`. Its `validate<Exec>(mesh)` method checks the layout and the extent of a Kokkos view. The caller fills ghosts and boundary slots. Interior faces use arithmetic interpolation by default, which allows a zero contribution. Boundary face `f` reads entry `n_cells + f - n_inner_faces`. This lets the [SA solver](../solvers/solver-turbulence.md) use zero eddy viscosity at a wall.

For an interior face with `w = owner_weight` in `[0, 1]` (where `phi_f = w * phi_owner + (1 - w) * phi_neighbour`, so `w = d_neighbour / (d_owner + d_neighbour)`):

| Interpolation | Formula |
|---|---|
| `ArithmeticCoefficient` | `Gamma_f = w * Gamma_owner + (1 - w) * Gamma_neighbour` |
| `HarmonicCoefficient` (default) | `Gamma_f = 1 / ((1 - w) / Gamma_owner + w / Gamma_neighbour)` |

The swapped weights in harmonic interpolation are intentional — they add the owner-side and neighbour-side resistances in series. At `w = 0.5`, this reduces to `2 * Gamma_owner * Gamma_neighbour / (Gamma_owner + Gamma_neighbour)`.

On interior faces, `InterpolatedCellCoefficient` requires **both cell values to be finite and strictly positive** (even for arithmetic interpolation) and returns an invalid input unchanged instead of averaging it away. Note this is stricter than `Coefficients::valid()`, which allows zero.

## 6. Evaluate conductivity directly at a face

A coefficient provider can evaluate a property model directly instead of reading a precomputed cell array. This example reads a ready **face-temperature** view (interpolation and boundary filling are up to the caller):

```cpp
template<class TemperatureView, class Properties>
struct ConductivityAtFace {
    TemperatureView temperature;
    Properties properties;

    template<class Context>
    KOKKOS_INLINE_FUNCTION krona::ComputeReal operator()(const Context& c) const
    {
        using R = krona::ComputeReal;
        struct State { R temperature; };
        const auto coefficients = properties.template evaluate<R>(
            State{static_cast<R>(temperature(static_cast<std::size_t>(c.face)))});
        return coefficients.valid() ? coefficients.thermal_conductivity
                                    : Kokkos::quiet_NaN_v<R>;
    }
};

const auto provider = ConductivityAtFace{face_temperature, model};
const auto heat_law = tr::IsotropicDiffusion{provider};
// Inside a face kernel:
// auto q_n = heat_law.outward_flux(face_context, dT_dn);
```

Evaluating the model at `T_face` can differ from interpolating precomputed cell conductivities when the model is nonlinear — choose whichever matches your discretization. `IsotropicDiffusion` is scalar only; it does not build a viscous stress tensor or Laplacian operator.

### Combining contributions

`properties::Sum` evaluates two transport laws at the same state, checks each result, then adds their viscosities and conductivities separately. Each law uses its own viscosity when evaluating its conductivity. For example, the second contribution can use a turbulent Prandtl number while the first uses a molecular Prandtl number.

```cpp
#include <krona/transport/properties/sum.hpp>
#include <krona/transport/diffusion/sum_coefficient.hpp>

const auto effective = props::Sum{molecular, additional};
effective.validate();
const auto c = effective.evaluate<krona::ComputeReal>(state);

const auto total = tr::SumCoefficient{base_coefficient, tr::FaceCoefficient{extra_faces}};
const auto diffusion = tr::IsotropicDiffusion{total};
```

The state must provide the inputs required by both laws. The caller supplies any spatially varying data at the evaluation point. Call `c.valid()` before use.

`SumCoefficient` accepts two face providers. The existing `validate_face_coefficient<Exec>` dispatch checks both providers. Each contribution must be finite and nonnegative. A vanishing second contribution recovers the first one exactly. Use a face field or custom provider for a contribution that can vanish. `InterpolatedCellCoefficient` requires positive cell coefficients. Summing interpolated contributions and harmonically interpolating the sum generally give different results. Choose the order that matches the discretization.

## 7. Ownership and execution

- Built-in models own their scalar parameters; `TransportProperties` owns its two policies by value. View-based coefficient providers store Kokkos views by value (managed views keep the allocation alive; unmanaged views borrow storage).
- `validate()` runs only on the host (no kernels, fences, or MPI).
- Evaluation, `valid()`, interpolation, and diffusion-law calls run inline wherever called, with no allocations, launches, fences, or MPI communication.
- Order dependent kernels on the same execution instance (or fence explicitly) before reading results on the host, exchanging halos, or destroying buffers. Keep ghost coefficients up to date for interior interpolation.
