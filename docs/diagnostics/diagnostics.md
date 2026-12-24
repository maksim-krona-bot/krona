# Diagnostics

`krona::diagnostics` collects error flags and event counters from Kokkos kernels on one execution-space instance and checks them on the host. Include `<krona/diagnostics/status.hpp>` and link `krona::diagnostics` (use `<krona/diagnostics/device_errors.hpp>` or `<krona/diagnostics/abort_errors.hpp>` for helper functions).

## Contents

- [1. Define a group](#1-define-a-group)
- [2. Run a batch](#2-run-a-batch)
- [3. Report errors from helper functions](#3-report-errors-from-helper-functions)
- [4. Rules and lifetime](#4-rules-and-lifetime)
- [5. Measure elapsed time](#5-measure-elapsed-time)

## 1. Define a group

A **group** is a named set of integer slots (flags or counters). Put the slot names in an enum starting at `0` ending with `Count`, and derive from or alias `Layout<Count, Value>`:

- `Value` is a non-`const` integer other than `bool` (default `std::uint32_t`). Use `std::uint64_t` for large counters.
- A group may optionally define a host `static void check(auto read)`; `read(slot)` returns that slot's recorded value.

```cpp
enum class Error { InvalidState, Count };
struct StateErrors : krona::diagnostics::Layout<Error::Count> {
    static void check(auto read) {
        krona::mpi::require(read(Error::InvalidState) == 0, "Invalid state");
    }
};

enum class Event { Fallback, Count };
using FluxEvents = krona::diagnostics::Layout<Event::Count, std::uint64_t>;
```

## 2. Run a batch

A **batch** is one `begin_async()` → `check()` cycle. One `Status` can hold several distinct groups and be reused across sequential batches:

```cpp
krona::diagnostics::Status<Exec, StateErrors, FluxEvents> status(exec);

status.begin_async(); // Resets all groups to 0 on exec.
auto errors = status.device_flags<StateErrors>(exec);
auto events = status.device_flags<FluxEvents>(exec);
// Launch kernels on exec capturing only `errors` / `events`:
//   errors.set(Error::InvalidState);   // atomically sets slot to 1
//   events.add(Event::Fallback);       // atomically adds 1 (or increment)

const auto report = status.check(); // Copies to host, fences exec, runs checks.
const auto fallbacks = report.get<FluxEvents>(Event::Fallback);
```

- `begin_async()` zeroes **every** group; unused groups stay `0`, so `check(read)` must accept `0`.
- For a single-group `Status`, call `status.device_flags(exec)` without the template argument.
- `check()` copies all slots in one transfer, waits on `exec`, runs each group's `check(read)` in registration order, and returns a `Report`.
- `Report` owns its host copy, so `report.get<Group>(slot)` stays valid across later batches and after `status` is destroyed.

## 3. Report errors from helper functions

Inside a kernel, call `flags.set(slot)` and skip writing the bad output directly. When a **device helper function** detects the error instead, pass an error object (`DeviceErrors` or `AbortErrors`) so the caller knows whether to skip the result:

```cpp
#include <krona/diagnostics/device_errors.hpp>

// Inside the kernel, start with a fresh local flag per evaluation:
bool failed = false;
const krona::diagnostics::DeviceErrors errors(flags, failed);
const auto result = evaluate(input, errors);
if (!errors.failed()) output(index) = result;
```

Inside `evaluate`, call `errors.fail(Error::InvalidState, "Invalid state")`:

| Error object | `fail(slot, message)` | `failed()` |
| --- | --- | --- |
| `DeviceErrors<Group>` | Sets `failed = true` and `flags.set(slot)`. Ignores `message` (`Group::check` supplies it). | `true` after `fail()`. |
| `AbortErrors` (`<krona/diagnostics/abort_errors.hpp>`) | Calls `Kokkos::abort(message)` immediately. Ignores `slot`. | Always `false`. |

Copies of `DeviceErrors` share the same local `bool`, so passing by value works. Keep that `bool` alive until `evaluate` returns.

## 4. Rules and lifetime

- `device_flags(exec)` requires the exact `Exec` instance passed to `Status(exec)` (available via `execution_space_instance()`).
- Do not nest batches or call `device_flags()` / `check()` outside an open batch (`pending()` is `true` from `begin_async()` to `check()`).
- `Status` is rank-local (no MPI reductions) and non-copyable. Keep it alive while kernels hold its `DeviceFlags`.
- Destroying a `Status` while `pending()` fences `exec` before freeing memory, but skips `Group::check`.

## 5. Measure elapsed time

Include `<krona/diagnostics/iteration_timer.hpp>` and construct an `IterationTimer` with a flag that enables timing. When enabled, `lap()` returns seconds since construction or the previous lap, and `total()` returns seconds since construction. Both return zero when disabled. The timer reads a host clock. If a phase queues asynchronous work, synchronize that work before calling `lap()` when its completion time is needed.