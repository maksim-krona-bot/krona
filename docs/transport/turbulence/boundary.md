# Turbulence boundary conditions

Use the physical patches you already set up for the flow. Each turbulence equation gets a [projected view](../../boundary/boundary.md) of those patches. It shares the mesh and the execution instance with the flow. It does not allocate face fields or copy the patch list.

Link `krona::transport_turbulence_boundary` for these adapters. The local models alone only need `krona::transport_turbulence`.

## One SA equation

```cpp
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>

namespace turb = krona::transport::turbulence;
const auto nu_bc = turb::sa::boundary_view(flow_bc, inlet_nu_tilde, backflow_nu_tilde);
const auto step = solver.iterate_steady(nu_bc, flux, diffusion, source);
```

Here `flow_bc` is the physical boundary manager. The [scalar solver](../../solvers/solver-scalar.md#5-nonlinear-updates) uses the same view for gradients, diffusion and convection. Give it the actual signed face flux for the current iteration.

Supply the working variable $\tilde\nu$ in units of area per time. Keep its sign, including on backflow. The input has the same units when the equation transports $\rho\tilde\nu$. The face mass flux already includes density.

| Flow patch | Face value for gradients and diffusion | What incoming fluid carries |
| --- | --- | --- |
| Velocity, total conditions or supersonic inlet | Prescribed inlet value | Inlet value |
| Pressure outlet | Zero normal gradient | Backflow value if the physical outlet allows it |
| Far field | Zero normal gradient | Ambient value supplied through the inlet argument |
| Supersonic outlet | Zero normal gradient | Reverse flow raises an error |
| Stationary or moving no-slip wall | Zero for SA, for any thermal condition | The flow solver enforces no penetration |
| Slip wall or symmetry | Zero normal gradient | The flow solver enforces no penetration |

The sign of each face flux decides whether fluid enters the domain. One outlet can have both directions at once. For example, a recirculation zone can bring fluid in near the wall while the core flows out. Only the incoming part reads the backflow value. The diffusion operator still uses a zero normal gradient over the whole outlet, including its usual tangential correction on skew faces.

You can omit the backflow argument if you expect only outflow. Incoming flux then triggers the scalar convection diagnostic. Supplying a value never overrides `BackflowMode::Reject`. Both `DirectionTemperature` and `TotalConditions` allow a turbulence profile. The flow model checks its own pressure, direction and thermal data.

For a closed cavity use `turb::sa::boundary_view(flow_bc)`. An inlet or far-field patch needs an explicit value. An unsupported physical condition raises an error when the view visits that patch.

## Profiles and multiple patches

Pass a number, a [patch array](../../boundary/boundary-scalar.md#5-profiles) or a device function that reads the face coordinates and time. Each evaluation uses the current time, so you can keep the same view as the flow evolves.

```cpp
struct Ramp {
    using Real = krona::ComputeReal;
    Real level;
    Real rate;
    Real slope;

    KOKKOS_INLINE_FUNCTION Real operator()(const krona::boundary::FaceContext<Real>& c) const {
        return level + rate * c.time + slope * c.y;
    }
};
```

If two inlets need different data, select the provider on the host. This example reads an array at one inlet and uses the ramp at all other inlets. The callback calls `emit` exactly once per active patch. Only the selected provider goes to the device.

```cpp
const auto data = krona::boundary::profile::patch_values(range, local_values);
const auto inlet = [data, range, ramp](krona::boundary::PatchRange patch, const auto& emit) {
    if (patch.patch_id == range.patch_id) emit(data);
    else emit(ramp);
};
const auto nu_bc = turb::sa::boundary_view(flow_bc, inlet, backflow_nu_tilde);
```

Use the same approach for several outlets. A patch array needs one value per local face in patch order. The view checks the range when it visits the patch. Keep the flow manager at a fixed address and keep all borrowed arrays alive until the kernels finish. After changing physical bindings, finalize the manager again. Existing views then see the new conditions.

## Other turbulence equations

Use `turb::boundary_view(flow_bc, wall, inlet, backflow)` once per scalar. Pass a scalar condition for `wall`, or a host callback that selects the condition by patch. For example, the SA helper passes `krona::boundary::scalar::FixedValue<Real>{0}`. Each equation can supply a different wall relation and its own profiles. The adapter has no dependency on a particular flow solver.
