# Included from the KRONA root after all library targets are defined.
add_library(krona_test_harness INTERFACE)
target_include_directories(krona_test_harness INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(krona_test_harness INTERFACE cxx_std_20)
target_link_libraries(krona_test_harness INTERFACE krona::execution krona::mpi krona::warnings)

# Host/MPI suites share the same test conventions without a Kokkos dependency.
add_library(krona_test_harness_host INTERFACE)
target_include_directories(krona_test_harness_host INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(krona_test_harness_host INTERFACE cxx_std_20)
target_link_libraries(krona_test_harness_host INTERFACE krona::mpi krona::warnings)

include("${CMAKE_CURRENT_SOURCE_DIR}/harness/cmake/KronaTests.cmake")

add_subdirectory(configuration)
add_subdirectory(math)
add_subdirectory(flow)
add_subdirectory(thermodynamics)
add_subdirectory(mesh)
add_subdirectory(fields)
add_subdirectory(diagnostics)
add_subdirectory(io)
add_subdirectory(halo)
add_subdirectory(linalg)

add_subdirectory(numerics)

add_subdirectory(boundary)

add_subdirectory(transport/properties)
add_subdirectory(transport/turbulence)
add_subdirectory(transport/balance)
add_subdirectory(transport/scalar)
add_subdirectory(transport/euler)
add_subdirectory(transport/viscous)
add_subdirectory(transport/incompressible)
add_subdirectory(solvers/options)

if(NOT KRONA_LINALG_BACKEND STREQUAL "NONE")
    add_subdirectory(solvers/scalar)
    add_subdirectory(solvers/incompressible)
    add_subdirectory(solvers/turbulence)
endif()