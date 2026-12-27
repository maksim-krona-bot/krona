# Build independent operator suites first; algebra-based solve tests require Trilinos.
add_subdirectory(diffusion)
add_subdirectory(convection/core)
add_subdirectory(transient)

# Keep native operator coverage available even when the algebra backend is disabled.
if(NOT KRONA_LINALG_BACKEND STREQUAL "TRILINOS")
    return()
endif()

add_executable(krona_test_scalar_block_assembly test_block_assembly.cpp)
target_link_libraries(krona_test_scalar_block_assembly PRIVATE krona_test_harness krona::transport_scalar krona::linalg)
krona_add_test(
    NAME "transport.scalar.cross_variable"
    TARGET krona_test_scalar_block_assembly
    CASE cross_variable
    LABELS "transport;scalar"
    TIMEOUT 120
    SERIAL)
foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.scalar.cross_variable_mpi${ranks}"
        TARGET krona_test_scalar_block_assembly
        CASE cross_variable
        RANKS "${ranks}"
        LABELS "transport;scalar;mpi"
        TIMEOUT 120
        SERIAL)
endforeach()

add_executable(krona_test_scalar_diffusion test_diffusion.cpp test_nonorthogonal.hpp)
target_link_libraries(krona_test_scalar_diffusion PRIVATE krona_test_harness krona::transport_scalar krona::linalg)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Scalar diffusion tests require an MPI launcher")
endif()
foreach(case IN ITEMS nonorthogonal_linear nonorthogonal_mixed nonorthogonal_float nonorthogonal_orthogonal nonorthogonal_iterations nonorthogonal_weights nonorthogonal_empty matrix_free additive residual bsr_slice linear normal_gradient fixed_flux robin source variable shared shared_assembly nonconvergence duplicate_faces strided_float empty float_solver)
    krona_add_test(
        NAME "transport.scalar.${case}"
        TARGET krona_test_scalar_diffusion
        CASE "${case}"
        TIMEOUT 120
        SERIAL)
endforeach()
foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.scalar.mpi${ranks}"
        TARGET krona_test_scalar_diffusion
        RANKS "${ranks}"
        TIMEOUT 180
        SERIAL)
endforeach()
set(cases correction_short_vector correction_bad_weight correction_nan correction_stale correction_short correction_slope pending pure_neumann bad_coefficient bad_source bad_metric stale_weight nonorthogonal bad_boundary bad_batch in_place wrong_graph)
set(expected "face_non_ortho_x" "normal metrics"
    "invalid correction data" "normal metrics" "gradient extent is too short" "correction-dependent boundary slope" "assembly pending" "pure Neumann" "coefficient must be finite and positive" "source density must be finite"
    "normal metrics" "normal metrics" "nonorthogonal geometry" "invalid affine boundary flux"
    "coefficient must be finite and positive" "in-place residual" "must share the face assembly graph")
list(LENGTH cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET cases "${i}" name)
    list(GET expected "${i}" diagnostic)
    krona_add_expect_failure_test(
        NAME "transport.scalar.reject_${name}"
        TARGET krona_test_scalar_diffusion
        CASE "${name}"
        EXPECT "${diagnostic}"
        TIMEOUT 45
        SERIAL)
endforeach()

add_subdirectory(convection)
