# MPI Wrapper

`krona::mpi` wraps MPI 3.1+ lifecycle, communicators, error handling, datatype mapping, and blocking host collectives. It enforces `MPI_ERRORS_RETURN` on owned communicators, aborts `MPI_COMM_WORLD` on fatal failures so peers do not hang, and avoids hidden synchronization or extra status collectives.

Link `krona::mpi` (publicly links `MPI::MPI_CXX`). Headers live under `<krona/mpi/*.hpp>`.

## Contents

- [1. Quick start](#1-quick-start)
- [2. Runtime and state queries](#2-runtime-and-state-queries)
- [3. Communicators](#3-communicators)
- [4. Errors and host validation](#4-errors-and-host-validation)
- [5. Collective status checks](#5-collective-status-checks)
- [6. Datatypes and reductions](#6-datatypes-and-reductions)
- [7. Blocking collectives](#7-blocking-collectives)
- [8. Raw records and packed exchanges](#8-raw-records-and-packed-exchanges)
- [9. Rules and limits](#9-rules-and-limits)

## 1. Quick start

Declare `Runtime` first so MPI stays alive until every communicator, datatype, and Kokkos object is destroyed, and wrap the body in `guarded()` so escaping C++ exceptions abort the whole job instead of hanging other ranks:

```cpp
#include <krona/mpi/collectives.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/runtime.hpp>

#include <cstdio>

int main(int argc, char** argv) {
    krona::mpi::Runtime runtime{argc, argv};
    return krona::mpi::guarded([&] {
        const auto world = krona::mpi::CommView::world();
        const int total_ranks = krona::mpi::allreduce<krona::mpi::Reduction::sum>(world, 1);
        if (world.rank() == 0) {
            std::printf("Running on %d ranks\n", total_ranks);
        }
        return 0;
    });
}
```

## 2. Runtime and state queries

Headers: `<krona/mpi/runtime.hpp>` and `<krona/mpi/context.hpp>`.

### `Runtime` and `ThreadLevel`

`Runtime` is a non-copyable, non-movable RAII guard:

- If MPI is **not initialized yet**, it calls `MPI_Init_thread` with `required` (default `ThreadLevel::funneled`) and takes ownership (`owns_mpi() == true`). Calling `finalize()` or destroying the guard calls `MPI_Finalize`.
- If MPI is **already active**, it verifies that the caller is on the MPI main thread and borrows the existing runtime (`owns_mpi() == false`). It never calls `MPI_Finalize`.
- In both cases it checks that MPI provided at least `required` (exposed via `thread_level()`), and aborts if MPI has already been finalized.

| `ThreadLevel` | MPI constant | Meaning |
| --- | --- | --- |
| `single` | `MPI_THREAD_SINGLE` | Single-threaded process. |
| `funneled` | `MPI_THREAD_FUNNELED` | Multiple threads allowed; only the main thread calls MPI. |
| `serialized` | `MPI_THREAD_SERIALIZED` | Multiple threads may call MPI, one at a time. |
| `multiple` | `MPI_THREAD_MULTIPLE` | Multiple threads may call MPI concurrently. |

Use `to_string(level)` for the MPI constant name. Always call `finalize()` (and let the destructor run) from the same C++ thread that constructed `Runtime`. Destroying an owning `Runtime` during exception unwinding aborts the job instead of calling `MPI_Finalize`.

### Context queries

| Function | Precondition | What it does |
| --- | --- | --- |
| `is_initialized()` | Any time | Returns `true` after `MPI_Init` / `MPI_Init_thread` (remains `true` after `MPI_Finalize`). |
| `is_finalized()` | Any time | Returns `true` after `MPI_Finalize`. |
| `is_active()` | Any time | Returns `true` only when initialized and not yet finalized. |
| `thread_level()` | MPI active | Queries the provided `MPI_THREAD_*` level via `MPI_Query_thread`. |
| `is_main_thread()` | MPI active | Returns `true` if this thread initialized MPI (`MPI_Is_thread_main`). |
| `require_main_thread()` | MPI active | On mismatch, prints to `stderr` and calls `std::_Exit(EXIT_FAILURE)` without calling MPI. |

## 3. Communicators

Header: `<krona/mpi/communicator.hpp>`.

### `CommView` (borrowed)

`CommView` holds a non-owning `MPI_Comm` handle plus cached `rank()` and `size()`. It never frees the handle and never changes its error handler.

- `CommView{}` creates an empty view (`is_null() == true`, `rank() == -1`, `size() == 0`) with no MPI calls.
- `CommView{raw}` queries rank and size once (MPI must be active for non-null handles).
- `CommView::world()` and `CommView::self()` borrow `MPI_COMM_WORLD` and `MPI_COMM_SELF`.
- `congruent_to(other)` calls `MPI_Comm_compare` locally and returns `true` for `MPI_IDENT` or `MPI_CONGRUENT`.

Keep the underlying communicator live while any `CommView` points to it.

### `Comm` (owned)

`Comm` uniquely owns an intracommunicator configured with `MPI_ERRORS_RETURN`. It is move-only (non-copyable), and its `view()` / `native()` accessors delete rvalue overloads so you cannot borrow from a temporary.

| Operation | Collective? | Notes |
| --- | --- | --- |
| `Comm::duplicate(parent)` | Yes | Calls `MPI_Comm_dup`, then installs `MPI_ERRORS_RETURN`. |
| `Comm::split(parent, color, key = 0)` | Yes | Every rank in `parent` must call it; `MPI_UNDEFINED` returns an empty `Comm`. |
| `Comm::adopt(raw)` | No | Takes ownership of a non-predefined handle, installs `MPI_ERRORS_RETURN`, and sets `raw = MPI_COMM_NULL`. Rejects `MPI_COMM_WORLD` and `MPI_COMM_SELF`. |
| `close()` / `~Comm()` | Yes (if non-empty) | Calls `MPI_Comm_free` and invalidates borrowed views. Aborts if MPI is inactive or during exception unwinding. |
| `release()` | No | Returns the raw handle without freeing it and leaves `Comm` empty. |
| `swap(other)` / `swap(a, b)` | No | Exchanges handles and cached metadata locally. |

Move-assigning into a non-empty `Comm` calls `close()` on the destination first, so move assignment is collective when the destination owns a live communicator.

### Shared-memory rank ordering

`rank_order_by_shared_memory(comm)` splits `comm` with `MPI_COMM_TYPE_SHARED`, identifies each shared-memory group by its smallest parent rank (leader), gathers leaders across `comm`, and returns a `SharedMemoryRankOrder`:

- `ranks`: permutation of `[0, comm.size())` with each shared-memory group contiguous, ordered by `(leader, parent rank)`.
- `groups`: number of shared-memory groups.

Requires active MPI and the MPI main thread.

## 4. Errors and host validation

Header: `<krona/mpi/error.hpp>`.

Fatal helpers print `[KRONA fatal] world rank=<r>`, the message, and `std::source_location` to `stderr`, then call `MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE)` while MPI is active (or `std::_Exit(EXIT_FAILURE)` otherwise). They do not unwind the stack or call `MPI_Finalize`.

| Function | Purpose |
| --- | --- |
| `check(error_code, operation)` | Aborts if `error_code != MPI_SUCCESS`. Use `MPI_ERRORS_RETURN` on objects so MPI errors reach `check()`. |
| `fatal(message)` | Prints `message` and terminates immediately (`[[noreturn]]`). |
| `require(condition, message)` | Calls `fatal(message)` when `condition` is `false`. |
| `guarded(function)` | Runs `function()`; converts escaping `std::exception` or unknown exceptions into `fatal()`. |
| `require_size(array, expected)` | Requires `array.size() == expected`. |
| `require_min_size(array, minimum)` | Requires `array.size() >= minimum`. |
| `require_csr<Offsets, Values, CheckMonotonicity>(offsets, values, rows)` | Checks `offsets.size() == rows + 1`, `offsets[0] == 0`, `offsets[rows] == values.size()`, and optional nondecreasing order. Does not inspect column indices. |
| `require_offsets<Offsets, CheckMonotonicity>(offsets, peers, entries)` | Like `require_csr`, but also allows empty `offsets` when `peers == 0 && entries == 0`. |
| `checked_product(a, b)` | Returns `a * b` after checking `std::size_t` overflow. |

## 5. Collective status checks

Header: `<krona/mpi/collective_status.hpp>`.

When ranks run local preparation work (parsing, validation, allocation) that can fail on only a subset of ranks, avoid entering MPI collectives from inside the failing branch or its `catch` block. Instead, record the error locally and check all ranks together afterward:

```cpp
krona::mpi::LocalError err;
try {
    // Local, non-collective preparation only.
} catch (const std::exception& e) {
    krona::mpi::set_local_error(err, e.what());
}
krona::mpi::require_collective_success(comm, err, "Mesh setup");
```

- `LocalError` is fixed-size and non-allocating: it copies up to 511 bytes of message text plus a null terminator. Use a fresh `LocalError` for each stage.
- `set_local_error()` makes no MPI calls and keeps only the first recorded failure (an empty message becomes `"Unspecified local preparation failure"`).
- `require_collective_success()` runs one `MPI_Allreduce` (`MPI_MIN`) to find the lowest failed rank. If all ranks succeeded, it returns normally. If any rank failed, only the lowest failed rank prints to `stderr`, all ranks wait at one `MPI_Barrier` so the message flushes, and then `MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE)` terminates the job.

Every rank—including failed ones—must reach `require_collective_success()` in matching order on the same live communicator.

## 6. Datatypes and reductions

Headers: `<krona/mpi/datatype.hpp>` and `<krona/mpi/collectives.hpp>`.

- `MpiDatatype<T>` accepts `char`, `wchar_t`, `std::byte`, signed/unsigned integers, `float`, `double`, `long double`, and (when defined by MPI) `bool` and `std::complex` of `float`, `double`, or `long double`. Top-level `const` and references are stripped; `volatile` and unmapped types are rejected.
- `datatype<T>()` returns the borrowed predefined `MPI_Datatype` handle (preferring fixed-width handles like `MPI_INT32_T` / `MPI_INT64_T` for matching integer types). Never commit or free it.
- `MpiReduction<Op, T>` pairs `MpiDatatype<T>` with a compatible `Reduction` enumerator at compile time:

| `Reduction` | MPI op | Allowed types (integers exclude `bool`, `char`, `wchar_t`) |
| --- | --- | --- |
| `sum`, `product` | `MPI_SUM`, `MPI_PROD` | Integers, floating-point, `std::complex` |
| `min`, `max` | `MPI_MIN`, `MPI_MAX` | Integers, floating-point |
| `logical_and`, `logical_or`, `logical_xor` | `MPI_LAND`, `MPI_LOR`, `MPI_LXOR` | Integers, `bool` |
| `bit_and`, `bit_or`, `bit_xor` | `MPI_BAND`, `MPI_BOR`, `MPI_BXOR` | Integers, `std::byte` |

## 7. Blocking collectives

Header: `<krona/mpi/collectives.hpp>`.

All wrappers run blocking MPI operations on **host memory** and a live intracommunicator, using `std::span` for buffers and metadata.

| Function | MPI call | Notes |
| --- | --- | --- |
| `barrier(comm)` | `MPI_Barrier` | One barrier; no extra checks around it. |
| `broadcast(comm, buffer_or_value, root = 0)` | `MPI_Bcast` | Buffer (`std::span`) and single-scalar overloads. |
| `allreduce<Op>(comm, send, recv)` | `MPI_Allreduce` | Separate non-overlapping buffers. |
| `allreduce<Op>(comm, value)` | `MPI_Allreduce` | Returns reduced scalar on every rank. |
| `allreduce_in_place<Op>(comm, buffer)` | `MPI_Allreduce` | Uses `MPI_IN_PLACE`. |
| `reduce<Op>(comm, send, recv, root = 0)` | `MPI_Reduce` | `recv` is only significant on `root`; other ranks may pass empty span. |
| `reduce<Op>(comm, value, root = 0)` | `MPI_Reduce` | Returns `std::optional<T>` (value on `root`, `std::nullopt` elsewhere). |
| `allgather(comm, send, recv)` | `MPI_Allgather` | Equal-sized blocks; `recv.size() == send.size() * comm.size()`. |
| `allgatherv(comm, send, recv, recv_counts, recv_displacements)` | `MPI_Allgatherv` | Variable-sized blocks; `send.size() == recv_counts[rank]`. |
| `alltoall(comm, send, recv, count = 1)` | `MPI_Alltoall` | Equal-sized blocks; `count` is elements per peer. |
| `alltoall_in_place(comm, buffer, count = 1)` | `MPI_Alltoall` | Uses `MPI_IN_PLACE`. |
| `alltoallv(comm, send, send_counts, send_disps, recv, recv_counts, recv_disps)` | `MPI_Alltoallv` | Exactly one data collective; pairwise counts must match across ranks. |
| `alltoallv_in_place(comm, buffer, counts, disps)` | `MPI_Alltoallv` | Uses `MPI_IN_PLACE`; counts must be pairwise symmetric. |

## 8. Raw records and packed exchanges

Header: `<krona/mpi/collectives.hpp>`.

### Exchanging structs (`RawRecord` + `RecordDatatype`)

`RawRecord<T>` accepts non-cv-qualified, trivially copyable, standard-layout class types. Records must share the same ABI and layout across all ranks and must not contain process-local pointers.

`RecordDatatype<T>` owns a committed contiguous `sizeof(T)`-byte datatype (`MPI_Type_contiguous` + `MPI_Type_commit`). Creation and freeing are local MPI calls (no communicator required). Reuse one instance across repeated exchanges and destroy or `close()` it before `MPI_Finalize`.

Pass it to the `RecordDatatype` overloads of `alltoallv()` or `alltoallv_packed()`. Counts and displacements are measured in **records**, not bytes.

### Packed variable-block exchanges (`alltoallv_packed`)

When each rank knows only what it wants to **send**, use `alltoallv_packed()` with a reusable `AlltoallvWorkspace`:

```cpp
krona::mpi::AlltoallvWorkspace ws;
std::vector<int> recv;
krona::mpi::alltoallv_packed(comm, send_counts, send_span, recv, ws);
const auto recv_counts = ws.received_counts();
const auto recv_disps = ws.received_displacements();
```

`alltoallv_packed()` performs:

1. Computes contiguous packed send displacements from `counts` (summing to `send.size()`).
2. Runs one `MPI_Alltoall` to exchange 1 `int` count per peer into `ws.recv_counts`.
3. Computes contiguous packed receive displacements and resizes `recv` to the total incoming count.
4. Runs one `MPI_Alltoallv` to transfer the payload.

There is no extra status collective; allocation exceptions call `fatal()` immediately so peers do not deadlock. `bool` is excluded on the `MpiDatatype` overload because `std::vector<bool>` is not contiguous. Views returned by `ws.received_counts()` and `ws.received_displacements()` expire when the workspace is reused or destroyed.

## 9. Rules and limits

- **Matching calls:** all ranks in `comm` must match collective call order, element types, counts, roots, and reduction operators.
- **Counts and displacements:** MPI 3.1 `int` values, measured in **elements** (or **records** for `RecordDatatype`), never bytes. Values exceeding `INT_MAX` abort.
- **No aliasing:** send, receive, and metadata buffers must not overlap, except in the explicit `*_in_place` wrappers.
- **Debug-only layout checks:** root bounds, buffer overlap, sizes, and variable-block layout bounds use `assert(...)` and compile out under `NDEBUG`. No wrapper inserts hidden status collectives.
- **Lifetime:** destroy or `close()` every `Comm` and `RecordDatatype` before `MPI_Finalize`. Do not call collective operations on host wrappers with device pointers.
