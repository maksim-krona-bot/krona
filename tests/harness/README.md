# KRONA Test Harness

Shared test infrastructure intended to replace the legacy `tests/common/` headers and duplicated per-directory `expect_failure.cmake` scripts incrementally.

Legacy tests continue using `tests/common/` until each module is migrated.

## CMake Targets

- `krona_test_harness`: interface target for Kokkos + MPI suites (links `krona::execution`, `krona::mpi`, `krona::warnings`).
- `krona_test_harness_host`: interface target for host/MPI-only suites without Kokkos (links `krona::mpi`, `krona::warnings`).

## Layout

- `assertions.hpp`: shared `check`, `equal`, and `near` implementations parameterized on a failure policy (zero Kokkos/MPI dependency).
- `runner.hpp`: Kokkos + MPI runner (`krona::test::Case`, `run`, `complete`, `Exec`/`Index`/`Real`/`Policy`, throwing assertions).
- `host_runner.hpp`: host/MPI-only runner (`krona::test::host::Case`, `run`, MPI-aborting assertions).
- `snapshot.hpp`: `host_snapshot()` (handles rank-1 strided views safely) and `upload_values()`.
- `fixtures/line_mesh.hpp`: standalone partitioned 1D hexahedral mesh and cell-face incidence builder.
- `fixtures/reconstruction.hpp`: standard `mesh_trace()` / `mesh_traces()` binders for transport fixtures.
- `cmake/expect_failure.cmake`: single negative-test launcher supporting literal or regex matching, optional fatal prefix checks, assertion-skip markers, and cleanup files.
- `cmake/KronaTests.cmake`: `krona_add_test()` and `krona_add_expect_failure_test()` helpers.

## Precision Note

`near()` intentionally uses a single deduced scalar type `T` for `actual`, `expected`, and `tolerance` so accidental `double`/`float` mismatches are caught during FP32/mixed-precision testing.
