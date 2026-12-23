if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Linalg tests require an MPI launcher")
endif()

add_executable(krona_test_linalg_graph test_graph.cpp)
target_link_libraries(krona_test_linalg_graph PRIVATE krona_test_harness krona::linalg_graph)
foreach(ranks IN ITEMS 1 2 3)
    set(case mesh_adapter)
    if(ranks GREATER 1)
        string(APPEND case "_mpi${ranks}")
    endif()
    krona_add_test(
        NAME "linalg.${case}"
        TARGET krona_test_linalg_graph
        RANKS "${ranks}"
        LABELS "linalg;mpi"
        TIMEOUT 60
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

if(KRONA_LINALG_BACKEND STREQUAL "NONE")
    return()
endif()

# The application startup path lets the algebra runtime own Kokkos.
add_executable(krona_test_linalg_runtime test_runtime.cpp)
target_link_libraries(krona_test_linalg_runtime PRIVATE krona_test_harness krona::linalg)
krona_add_test(
    NAME linalg.runtime_ownership
    TARGET krona_test_linalg_runtime
    RANKS 2
    LABELS "linalg;mpi"
    TIMEOUT 60
    SERIAL
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")

if(KRONA_LINALG_BACKEND STREQUAL "AMGX")
    add_executable(krona_test_linalg_amgx test_amgx.cpp)
    target_link_libraries(krona_test_linalg_amgx PRIVATE krona_test_harness krona::linalg)
    foreach(ranks IN ITEMS 1 2)
        krona_add_test(
            NAME "linalg.amgx_mpi${ranks}"
            TARGET krona_test_linalg_amgx
            RANKS "${ranks}"
            LABELS "linalg;amgx;mpi"
            TIMEOUT 180
            SERIAL)
    endforeach()
    return()
endif()

# The shared harness owns MPI/Kokkos; each case adds the algebra runtime.
add_executable(krona_test_linalg test_linalg.cpp)
target_link_libraries(krona_test_linalg PRIVATE krona_test_harness krona::linalg)

# Register a positive case, or the whole positive suite, with the requested MPI size.
function(krona_add_linalg_test name ranks)
    krona_add_test(
        NAME "linalg.${name}"
        TARGET krona_test_linalg
        RANKS "${ranks}"
        LABELS "linalg;mpi"
        TIMEOUT 180
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false"
        ARGS ${ARGN})
endfunction()

# A small first case isolates MPI/Kokkos/Tpetra startup from numerical work.
set(cases initialization mapping stopping verification bsr_verification blocking_transfers empty minres_indefinite fields_left fields_right
    precision_bridge gmres fgmres bicgstab cg minres ifpack amg amg_reuse
    mixed_precision float_solver bsr_mapping bsr_solvers bsr_ifpack bsr_amg bsr_amg_reuse
    bsr_mixed_precision bsr_empty bsr_factory multiple_fields_left multiple_fields_right)
foreach(case IN LISTS cases)
    krona_add_linalg_test("${case}" 1 "${case}")
endforeach()
set_tests_properties(linalg.initialization PROPERTIES TIMEOUT 60)

# No case argument runs all positive cases with one MPI/Kokkos startup.
foreach(ranks IN ITEMS 2 3)
    krona_add_linalg_test("mpi${ranks}" "${ranks}")
endforeach()

# Pair each invalid call with the diagnostic that distinguishes the intended failure.
set(cases duplicate_column missing_owner pending_read pending_write pending_matrix_read
    bicgstab_left bad_method precision_overflow bsr_zero_block bsr_wrong_map bsr_pending_read
    bsr_wrong_values bsr_precision_overflow pack_mismatch pack_short expanded_gid_overflow bsr_different_blocks
    bsr_overlap bsr_kokkos_amg)
set(expected "duplicate column" "column has no owner" "pending reads or writes"
    "pending reads or writes" "pending reads or writes" "requires right preconditioning"
    "NO_SUCH_METHOD" "nonfinite in the preconditioner precision" "nonpositive component count"
    "vectors must share" "pending reads or writes" "wrong BSR coefficient count"
    "nonfinite in the preconditioner precision" "field pack/DOF size mismatch"
    "field is shorter" "expanded GID overflows" "component count differs between ranks"
    "block SCHWARZ requires zero overlap" "block AMG requires use kokkos refactor=false")
list(LENGTH cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET cases "${i}" name)
    list(GET expected "${i}" diagnostic)
    # Different block widths require two ranks to expose a collective disagreement.
    if(name STREQUAL "bsr_different_blocks")
        set(ranks 2)
    else()
        set(ranks 1)
    endif()
    krona_add_expect_failure_test(
        NAME "linalg.reject_${name}"
        TARGET krona_test_linalg
        CASE "${name}"
        EXPECT "${diagnostic}"
        RANKS "${ranks}"
        TIMEOUT 45
        LABELS "linalg;mpi;negative"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
