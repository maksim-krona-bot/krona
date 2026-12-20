# Diagnostics

Include `<krona/diagnostics/status.hpp>` and link `krona::diagnostics`. A status collects error flags and event counts from kernels submitted on one Kokkos execution instance. A solver can register several diagnostic groups in one status and reuse it across sequential batches.

## Define a group

Declare an enum with contiguous slot indices starting at zero and a final count. Use `Layout` with the count and the integer type for the group's slots. The default storage is 32-bit unsigned. Use a wider type for large event counts. Each group can supply a host `check(read)` for its error flags. The function `read(slot)` returns a value from that group.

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

## Run a batch

```cpp
krona::diagnostics::Status<Exec, StateErrors, FluxEvents> status(exec);
status.begin_async();
auto errors = status.device_flags<StateErrors>(exec);
auto events = status.device_flags<FluxEvents>(exec);
// Submit kernels on exec. Capture only the views they use.
// A kernel can call errors.set(Error::InvalidState) or events.add(Event::Fallback).
const auto report = status.check();
const auto fallbacks = report.get<FluxEvents>(Event::Fallback);
```

`begin_async()` queues a reset of every registered group. A batch can use any subset of the groups. Use `set` for flags and `add` for counters. Both write atomically to a slot. The device writers borrow the status buffer and are valid for submissions within that batch. For a status with one group, `device_flags(exec)` selects that group.

Call `check()` before consuming results that may be invalid. It queues one packed copy to the host, waits for the execution instance, and runs the optional group checks in registration order. Unused groups have zero values, so their checks should accept a clear group. Keep the returned report if you need the recorded values. It owns its data and stays valid after the next batch or after the status is destroyed.

The status is local to a rank. Any global count or decision is the caller's responsibility. Destroying a status with an open batch waits for pending writes. Use `check()` to run the group checks and collect the counts.

## Report an error from a device function

Use `flags.set(slot)` when the kernel can detect the error and skip its output in the same place. If a helper detects the error and its caller writes the result, pass a `DeviceErrors` handler. It marks the batch flag and tells the caller to skip this result.

```cpp
#include <krona/diagnostics/device_errors.hpp>

// In the kernel, start a new local flag for each evaluation.
bool failed = false;
const krona::diagnostics::DeviceErrors errors(flags, failed);
const auto result = evaluate(input, errors);
if (!errors.failed()) output(index) = result;
```

When a function called by the kernel finds an invalid state, it calls `errors.fail(Error::InvalidState, "Invalid state")`. This sets the shared error flag and marks the current result as failed. After the function returns, the kernel checks `errors.failed()` before writing the result. You can pass `DeviceErrors` by value because its copies refer to the same local flag. On the host, call `status.check()` to wait for the kernels and run the group's error checks.

To stop the run as soon as the function detects an error, include `<krona/diagnostics/abort_errors.hpp>` and pass `AbortErrors{}` to that function. The function still calls `errors.fail(slot, message)`. With `AbortErrors`, this call stops the run immediately and prints the message.