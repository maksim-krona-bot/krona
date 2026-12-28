# Build KRONA

Install the dependencies using [SETUP.md](setup.md), then run the commands below from the root of the KRONA repository. The examples use Ninja.

## Requirements

KRONA requires CMake 3.28 or newer, a C++20 compiler compatible with the installed dependencies, MPI 3.1 or newer, parallel HDF5 1.10 or newer, and Kokkos. CMake uses an installed toml++ package or the bundled headers in `external/tomlplusplus/include`.

The default build uses Trilinos 17.2.1 or newer with Tpetra, Belos, Ifpack2, MueLu, and its bundled Kokkos. The mesh tools also require parallel CGNS with 64-bit indices, distributed KaMinPar (`dKaMinPar`), and TBB. The `AMGX` and `NONE` linear algebra selections find Kokkos 5.2 or newer directly.

## 1. Configure

This example uses the unified Open MPI and CUDA-enabled Trilinos installation from [SETUP.md](setup.md). It builds KRONA for Serial with double precision and enables the tests. Adjust the paths if your dependencies live elsewhere.

```bash
OMPI_CXX="$PWD/deps/src/trilinos-17.2.1/packages/kokkos/bin/nvcc_wrapper" \
cmake -S . -B build/serial-fp64 -G Ninja \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/deps/install/trilinos-17.2.1;$PWD/deps/install/cgns-4.5.2-i64;$PWD/deps/install/kaminpar-3.7.3" \
    -DKRONA_EXECUTION_SPACE=SERIAL \
    -DKRONA_PRECISION_PROFILE=FP64 \
    -DKRONA_LOCAL_INDEX_BITS=32 \
    -DKRONA_LINALG_BACKEND=TRILINOS \
    -DKRONA_GLOBAL_INDEX_BITS=64 \
    -DBUILD_TESTING=ON
```

`OMPI_CXX` tells Open MPI's `mpicxx` which C++ compiler to invoke. With the CUDA-enabled dependency build from `SETUP.md`, keep `nvcc_wrapper` for both configuration and compilation, including when KRONA selects Serial or OpenMP. If you followed the [CPU-only recipe](setup.md), use the `deps/install/trilinos-17.2.1-cpu` prefix and omit `OMPI_CXX` in both steps.

To select another execution space with Trilinos, rerun the configure command with the corresponding build directory and execution space.

| Build directory | `KRONA_EXECUTION_SPACE` | Dependency setup |
| --- | --- | --- |
| `build/openmp-fp64` | `OPENMP` | Kokkos and Tpetra with OpenMP enabled. The unified installation above supports it. |
| `build/cuda-fp64` | `CUDA` | CUDA-enabled Kokkos and Tpetra. The same unified installation supports it. |
| `build/hip-fp64` | `HIP` | Use the `deps/install/trilinos-17.2.1-hip` prefix and set `OMPI_CXX` to the matching ROCm compiler. See the [HIP recipe](setup.md#79-switching-from-cuda-to-hip). |

KRONA selects one execution space at compile time. Install dependencies with the desired backend and GPU architecture before configuring KRONA. Use a fresh build directory when changing the compiler or dependency installation.

### CUDA with AmgX

Build [AmgX with MPI](setup.md#9-build-amgx-with-mpi) using the same MPI and CUDA installations as KRONA. Use CUDA-enabled Kokkos built for your GPU. Supply its install prefix via `CMAKE_PREFIX_PATH`. If you already built CUDA-enabled Trilinos, its prefix can serve as the Kokkos prefix because it exports `KokkosConfig.cmake`.

```bash
export OMPI_CXX="$PWD/deps/src/trilinos-17.2.1/packages/kokkos/bin/nvcc_wrapper"
cmake -S . -B build/cuda-amgx-fp64 -G Ninja \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/deps/install/amgx-2.5.0;$PWD/deps/install/trilinos-17.2.1;$PWD/deps/install/cgns-4.5.2-i64;$PWD/deps/install/kaminpar-3.7.3" \
    -DKRONA_EXECUTION_SPACE=CUDA \
    -DKRONA_LINALG_BACKEND=AMGX \
    -DKRONA_PRECISION_PROFILE=FP64 \
    -DBUILD_TESTING=ON
cmake --build build/cuda-amgx-fp64 --parallel 2
```

Adjust the compiler wrapper and prefixes to match your installation. The AmgX prefix must provide `include/amgx_c.h` and the shared `libamgxsh.so`. CMake reports the selected execution space and linear algebra backend independently.

## 2. Build

Build all enabled targets with the following command.

```bash
OMPI_CXX="$PWD/deps/src/trilinos-17.2.1/packages/kokkos/bin/nvcc_wrapper" \
    cmake --build build/serial-fp64 --parallel 2
```

Use the same compiler setup as in the configure step. Use `--target krona_compressible_solver` or `--target krona_incompressible_solver` to build one flow application and its dependencies. Adjust `--parallel 2` for the available memory and CPU cores.

| Application target | Required options | Executable relative to the build directory |
| --- | --- | --- |
| `krona_mesh_generator` | `KRONA_ENABLE_CGNS` | `apps/mesh_generator/krona_mesh_generator` |
| `krona_mesh_partitioner` | `KRONA_ENABLE_CGNS`, `KRONA_ENABLE_PARTITIONING` | `apps/mesh_partitioner/krona_mesh_partitioner` |
| `krona_scalar_transport` | `KRONA_LINALG_BACKEND=TRILINOS` or `AMGX` | `apps/scalar_transport/krona_scalar_transport` |
| `krona_compressible_solver` | `KRONA_LINALG_BACKEND=TRILINOS` or `AMGX` | `apps/compressible_solver/krona_compressible_solver` |
| `krona_incompressible_solver` | `KRONA_LINALG_BACKEND=TRILINOS` or `AMGX` | `apps/incompressible_solver/krona_incompressible_solver` |

All five applications also require `KRONA_BUILD_APPLICATIONS=ON`.

## 3. Run the tests

Configure with `BUILD_TESTING=ON` and build the test targets using the full build command above. CTest launches the MPI tests with their required rank
counts. The first command runs the full suite, and the second runs the linear algebra tests.

```bash
ctest --test-dir build/serial-fp64 --output-on-failure
ctest --test-dir build/serial-fp64 --output-on-failure -R '^linalg\.'
```

Use the AmgX build directory for the CUDA solver and assembly integration tests.

```bash
ctest --test-dir build/cuda-amgx-fp64 --output-on-failure \
    -R '^linalg\.(amgx_|runtime_ownership)|^transport\.(euler\.jacobian_|scalar\.transient\.native)'
```

The AmgX suite runs with one and two MPI ranks. Kokkos selects the device for each rank, and AmgX follows that selection. On a single-GPU machine with the device visible to both ranks, the two-rank case exercises MPI through that device.

## Build options

The defaults below apply to a fresh, top-level build. For a single-config generator such as Ninja, KRONA uses `RelWithDebInfo` when `CMAKE_BUILD_TYPE` is omitted.

| Option | Values | Default |
| --- | --- | --- |
| `KRONA_EXECUTION_SPACE` | `SERIAL`, `OPENMP`, `CUDA`, `HIP` | `SERIAL` |
| `KRONA_PRECISION_PROFILE` | `FP32`, `FP64`, `MIXED` | `FP64` |
| `KRONA_LOCAL_INDEX_BITS` | `32`, `64` | `32` |
| `KRONA_GLOBAL_INDEX_BITS` | `32`, `64` | `64` |
| `KRONA_BUILD_APPLICATIONS` | `ON`, `OFF` | `ON` |
| `BUILD_TESTING` | `ON`, `OFF` | `OFF` |
| `KRONA_ENABLE_CGNS` | `ON`, `OFF` | `ON` |
| `KRONA_ENABLE_PARTITIONING` | `ON`, `OFF` | `ON` |
| `KRONA_LINALG_BACKEND` | `TRILINOS`, `AMGX` (CUDA), `NONE` | `TRILINOS` |
| `KRONA_WARNINGS_AS_ERRORS` | `ON`, `OFF` | `OFF` |

### Precision and index widths

`FP32` uses `float` for all roles. `FP64` uses `double`. With `MIXED`, each option below accepts `FP32` or `FP64`.

| Option | C++ type alias | Default in `MIXED` |
| --- | --- | --- |
| `KRONA_MIXED_STORAGE_PRECISION` | `krona::StorageReal` | `FP32` |
| `KRONA_MIXED_COMPUTE_PRECISION` | `krona::ComputeReal` | `FP64` |
| `KRONA_MIXED_ACCUMULATION_PRECISION` | `krona::AccumulationReal` | `FP64` |
| `KRONA_MIXED_GEOMETRY_PRECISION` | `krona::GeometryReal` | `FP64` |
| `KRONA_MIXED_SOLVER_PRECISION` | `krona::SolverReal` | `FP64` |
| `KRONA_MIXED_PRECONDITIONER_PRECISION` | `krona::PreconditionerReal` | `FP32` |

AmgX uses `SolverReal` for the matrix, the vectors, the iterative solver and its preconditioner. `KRONA_MIXED_PRECONDITIONER_PRECISION` controls the Trilinos preconditioner. In a `MIXED` build, set `KRONA_MIXED_SOLVER_PRECISION=FP32` and `KRONA_MIXED_STORAGE_PRECISION=FP64` for FP32 algebra with FP64 physics fields. Compute, accumulation and geometry already default to FP64 in this profile.

Trilinos must provide Tpetra instantiations for the selected execution space and for both the solver and preconditioner scalar types. KRONA's Tpetra
adapter uses `int` local ordinals and `long long` global ordinals. The two KRONA index-width options control the mesh types `LocalIndex` and
`GlobalIndex` independently of those Tpetra types and of the mesh file format. A 64-bit `LocalIndex` still leaves Tpetra's local `int` limit in place.

CMake prints the effective types and writes them to `<build-dir>/generated/include/krona/config.hpp`. Use separate build directories for different backends, precision profiles, or index widths. Link KRONA modules built with the same configuration.

## If configuration fails

| Error | What to check |
| --- | --- |
| CMake finds serial HDF5, the wrong MPI build, or a shared library for static CGNS | Set `HDF5_ROOT` or `HDF5_C_COMPILER_EXECUTABLE` to the intended parallel installation and configure in a fresh build directory. For the CGNS recipe in `SETUP.md`, use an installation that provides the static HDF5 archive. |
| CGNS is found but fails the link or index-width probe | Use a parallel CGNS build with 64-bit `cgsize_t` linked against the same MPI and HDF5 installation. Point `CMAKE_PREFIX_PATH` to that installation. |
| Kokkos or Tpetra rejects the execution space | Check which backends are enabled in the packages selected by `CMAKE_PREFIX_PATH`. For Trilinos, check the Tpetra instantiations for the selected backend and scalar types as well. |
| CMake cannot find toml++ | Keep the bundled header or set `KRONA_TOMLPLUSPLUS_INCLUDE_DIR` to the directory containing `toml++/`. |
| MPI tests use the wrong launcher | Set `MPIEXEC_EXECUTABLE` to the launcher from the MPI installation used to build KRONA. |

Configuration checks that the required dependency APIs compile and link. Run CTest with the selected backend to exercise the runtime setup.