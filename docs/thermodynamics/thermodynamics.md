# Thermodynamics

`krona::thermodynamics` provides local material models and conversions between thermodynamic variables. It is header-only (`state.hpp`, `ideal_gas.hpp`, `constant_density.hpp`); link `krona::thermodynamics` in CMake.

The module does not store fields, include velocity in the state, compute transport coefficients, or loop over the mesh. Call a model directly on the host or inside a Kokkos kernel.

```cpp
#include <krona/thermodynamics/ideal_gas.hpp>
#include <krona/thermodynamics/constant_density.hpp>
namespace thermo = krona::thermodynamics;
```

## Contents

- [1. Available models](#1-available-models)
- [2. State types](#2-state-types)
- [3. IdealGas](#3-idealgas)
- [4. Constant-density materials](#4-constant-density-materials)
- [5. Custom EOS requirements](#5-custom-eos-requirements)

## 1. Available models

| Model | Purpose | Defaults |
|---|---|---|
| `IdealGas<Real>` | Calorically perfect gas with constant specific heats | `gamma = 1.4`, `gas_constant = 287.05`, `reference_temperature = 1`, `reference_pressure = 1` |
| `ConstantDensity<Real>` | Nonthermal incompressible material | `rho = 1000` |
| `ThermalConstantDensity<Real>` | Incompressible material with constant specific heat | `rho = 1000`, `specific_heat = 4200`, `reference_temperature = 273` |

`Real` defaults to `ComputeReal` and stores the model parameters. Evaluation methods deduce their scalar type `S` from their arguments and return results in `S`; pass both arguments with the same type. `IdealGas::cv()` and `cp()` return `Real` and are cast to `S` inside state conversions.

Set parameters and call `validate()` on the host before using a model in kernels. Use one consistent unit system everywhere — the module does no unit conversion.

## 2. State types

`State<S>` holds the full thermodynamic state:

| Member | Meaning | SI units |
|---|---|---|
| `pressure` | Static pressure | Pa |
| `temperature` | Absolute temperature | K |
| `density` | Mass density | kg/m³ |
| `internal_energy` | Specific internal energy `e` (no kinetic energy) | J/kg |
| `enthalpy` | Specific static enthalpy `h = e + p / rho` | J/kg |
| `entropy` | Specific entropy relative to the model's reference | J/(kg·K) |
| `sound_speed` | Adiabatic sound speed | m/s |

`AcousticState<S>` keeps the five fields needed by fluxes and primitive recovery (`pressure`, `temperature`, `density`, `internal_energy`, `sound_speed`) and skips `enthalpy` and `entropy`.

`State` and `AcousticState` do not store velocity, heat capacities, or total energy. Their default-initialized zeros are not a valid ideal-gas state.

## 3. IdealGas

```cpp
thermo::IdealGas<double> gas;
gas.gamma = 1.4;
gas.gas_constant = 287.05;
gas.reference_temperature = 300.0;
gas.reference_pressure = 101325.0;
gas.validate();

const auto q = gas.from_pT(101325.0, 300.0);
const auto from_re = gas.from_rhoe(q.density, q.internal_energy);
const auto from_ps = gas.from_ps(90000.0, q.entropy);
const auto from_hs = gas.from_hs(q.enthalpy, q.entropy);
```

Relations used:

$$c_v=\frac{R}{\gamma-1},\qquad c_p=\gamma c_v,\qquad \rho=\frac{p}{RT},\qquad e=c_vT,\qquad h=c_pT,$$
$$s=c_p\ln\frac{T}{T_{\rm ref}}-R\ln\frac{p}{p_{\rm ref}}, \qquad a=\sqrt{\gamma RT}.$$

The reference parameters only set `s(T_ref, p_ref) = 0`. Energy always uses absolute `T` (`e = cv * T`, `h = cp * T`).

| Method | Behavior |
|---|---|
| `validate()` | Host check: all parameters finite, `gamma > 1`, `R > 0`, and both reference values positive. |
| `cv()`, `cp()` | Constant specific heats in `Real`. |
| `from_pT(p, T)` | Returns `State<S>`. Calls `Kokkos::abort` if `p` or `T` is nonpositive or nonfinite. |
| `from_rhoe(rho, e)` | Computes `T = e / cv` and `p = rho * R * T`, then calls `from_pT`. Recomputed `rho` and `e` may differ slightly by rounding. Aborts on bad input. |
| `from_ps(p, s)` | Inverts entropy at fixed `p`, then calls `from_pT`. Aborts if `p` or recovered `T` is invalid. |
| `from_hs(h, s)` | Sets `T = h / cp`, inverts `p` from entropy, then calls `from_pT`. Aborts if recovered `p` or `T` is invalid. |
| `rhoe_derivatives(rho, e)` | Returns `RhoEDerivatives<S>` without checking inputs. |

`RhoEDerivatives<S>` holds the partial derivatives in `(rho, e)` coordinates:

| Member | Meaning | Ideal-gas value |
|---|---|---|
| `dp_drho_e` | `∂p/∂rho` at constant `e` | `(gamma - 1) * e` |
| `dp_de_rho` | `∂p/∂e` at constant `rho` | `(gamma - 1) * rho` |
| `dT_drho_e` | `∂T/∂rho` at constant `e` | `0` |
| `dT_de_rho` | `∂T/∂e` at constant `rho` | `1 / cv` |

### Non-aborting acoustic evaluation

These `[[nodiscard]]` methods skip enthalpy and entropy (no logarithms) and return `bool`:

| Method | Inputs |
|---|---|
| `try_acoustic_from_pT(p, T, state)` | Pressure and temperature |
| `try_acoustic_from_rhoe(rho, e, state)` | Density and specific internal energy |
| `try_acoustic_from_rhop(rho, p, state)` | Density and pressure |

Each returns `true` only when the inputs and all five output fields are finite and positive. On failure it returns `false` and leaves `state` unchanged.

For splitting conservative variables `(rho, rho*u, rho*E)` into `(rho, u, e)` before calling `from_rhoe()` or `try_acoustic_from_rhoe()`, see [FLOW](../flow/flow.md).

### Kernel example

```cpp
using Exec = krona::execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

Exec exec{};
Kokkos::View<double*, Space> density("density", count);

Kokkos::parallel_for("thermodynamics/density", Policy(exec, 0, count),
    KOKKOS_LAMBDA(std::size_t i) {
        thermo::AcousticState<double> q;
        if (gas.try_acoustic_from_pT(pressure(i), temperature(i), q))
            density(i) = q.density;
    });
exec.fence("density ready");
```

If several values from one state are needed in a kernel, evaluate it once and reuse the local result.

## 4. Constant-density materials

```cpp
thermo::ConstantDensity<double> liquid{1000.0};
liquid.validate();
const double rho = liquid.density(0.0); // Temperature is ignored.

thermo::ThermalConstantDensity<double> thermal{1000.0, 4200.0, 273.0};
thermal.validate();
const double thermal_rho = thermal.density(300.0);        // 1000.0
const double e = thermal.internal_energy(300.0);          // 113400 J/kg
const double h = thermal.enthalpy(100000.0, 300.0);       // 113500 J/kg
```

`ThermalConstantDensity` uses constant `rho`, `e = specific_heat * (T - reference_temperature)`, and `h = e + p / rho`. Since `e(T_ref) = 0`, negative `e` below `T_ref` is valid. Neither model provides entropy, sound speed, or inverse conversions.

`validate()` checks that all parameters are finite and positive. Evaluation methods do not check their inputs, and `density(T)` ignores `T`.

## 5. Custom EOS requirements

There is no base class or runtime registration. Pass a device-copyable type with `const` evaluation methods directly to consumers as a template parameter.

### AcousticEOS concept

`AcousticEOS<EOS, S>` checks only two signatures and their exact return type:

```cpp
static_assert(thermo::AcousticEOS<thermo::IdealGas<double>, double>);
// eos.from_pT(S p, S T)       -> thermo::State<S>
// eos.from_rhoe(S rho, S e)   -> thermo::State<S>
```

It does **not** check `validate()`, device accessibility, physical validity, or optional methods like `try_acoustic_*()`, `from_ps()`, `from_hs()`, or `rhoe_derivatives()`.

For a custom EOS to work with the rest of KRONA:

- Keep `from_pT` and `from_rhoe` consistent with `h = e + p / rho`, an adiabatic sound speed, and one explicit energy/entropy reference.
- Provide host `void validate() const`.
- Mark device-called methods `KOKKOS_INLINE_FUNCTION` and template them on scalar type `S` if mixed precision is needed.
- Keep any table data in memory accessible to the execution space, with no host pointers or virtual calls in device code.
- Handle invalid inputs explicitly without throwing C++ exceptions on the device or silently substituting another state.

### Minimal shifted-energy example

```cpp
struct ShiftedIdealGas {
    thermo::IdealGas<double> gas{};
    double energy_shift = -1e6; // J/kg, added to e and h.

    void validate() const {
        gas.validate();
        krona::mpi::require(std::isfinite(energy_shift),
                            "ShiftedIdealGas: nonfinite energy shift");
    }

    template <class S>
    KOKKOS_INLINE_FUNCTION thermo::State<S> from_pT(S p, S T) const {
        auto q = gas.from_pT(p, T);
        q.internal_energy += static_cast<S>(energy_shift);
        q.enthalpy += static_cast<S>(energy_shift);
        return q;
    }

    template <class S>
    KOKKOS_INLINE_FUNCTION thermo::State<S> from_rhoe(S rho, S e) const {
        const auto q = gas.from_rhoe(rho, e - static_cast<S>(energy_shift));
        return from_pT(q.pressure, q.temperature);
    }
};

static_assert(thermo::AcousticEOS<ShiftedIdealGas, double>);
```

Always convert between conservative energy and `e` using the same reference (`e = (rho * E) / rho - |u|^2 / 2`). Negative `e` is allowed by `AcousticEOS` itself, though unshifted `IdealGas` rejects `e <= 0`.

### What each consumer requires

| Consumer | Requirements |
|---|---|
| `boundary::physical::Compressible<EOS, Policy>` | Host `validate()`, `from_pT()`, `from_rhoe()`. Pressure outlets, total-condition inlets, and far-field faces also need a characteristic policy. |
| `boundary::physical::PerfectGasCharacteristics` | `IdealGas<Real>` for `validate()` and `far_field()` (which calls `try_acoustic_from_pT`). `inlet()` and `outlet()` are templated on `EOS` and use `gamma`, `gas_constant`, `from_pT`, `from_ps`, and `from_hs`. |
| Custom characteristic policy | Host `validate(const EOS&)`, plus the device-callable `inlet`, `outlet`, and/or `far_field` methods your boundary conditions use, returning `flow::Primitive<S, true>`. |
| `boundary::physical::Incompressible<Material, Thermal>` | Host `validate()` and `density(S)` (receives `T` if `Thermal` is true, `0` otherwise). |
| `numerics::riemann` state adapters | Generic `from_pT()` and `from_conservative()` call `eos.from_pT` / `eos.from_rhoe`. `IdealGas` has specialized overloads that skip entropy and return marker states instead of aborting. |
| `numerics::riemann::Roe` | Unshifted calorically perfect gas matching its `gamma`. Incompatible with `ShiftedIdealGas`. |
| `transport::euler::Thermodynamics<EOS, Domain>` | Host `validate()` and `from_pT()`. Supply a `Domain` guard if finite positive `p, T` are not sufficient. |
| `transport::euler::RusanovWallPressure` | `Thermodynamics<IdealGas<Parameter>, Domain>`. |
| `transport::viscous` linearization | Uses `try_acoustic_from_pT` when available (else `from_pT`) and `rhoe_derivatives` via `flow::primitive_from_conservative_jacobian`. |
| `flow` state Jacobians | `rhoe_derivatives(rho, e)`. See [FLOW](../flow/flow.md). |
| `solvers::compressible::Solver` | Calorically perfect EOS with `validate()`, `try_acoustic_from_pT()`, `try_acoustic_from_rhoe()`, `rhoe_derivatives()`, and constant `cv()`. |
| Transport properties | `cp()` is not part of `AcousticEOS`; pass heat capacity to the transport-property model explicitly. |

The current compressible Euler and physical-boundary paths assume finite positive pressure, temperature, density, and sound speed. When adding a custom EOS, test conversion round trips, `h = e + p / rho`, sound speed, and any derivatives over its valid domain, and verify every consumer you pair with it supports its energy reference.
