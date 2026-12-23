# Flux invariants, exact discontinuities, device kernels and Sod evolution are module tests.
add_executable(krona_test_riemann test_riemann.cpp)
target_link_libraries(krona_test_riemann PRIVATE
    krona_test_harness krona::riemann)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Riemann tests require an MPI launcher")
endif()

foreach(case IN ITEMS consistency contacts fallback eos device sod)
    krona_add_test(
        NAME "numerics.riemann.${case}"
        TARGET krona_test_riemann
        CASE "${case}"
        LABELS "numerics;riemann"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# mpi::require terminates the process; validate the diagnostic in a child run.
krona_add_expect_failure_test(
    NAME numerics.riemann.reject_gamma
    TARGET krona_test_riemann
    CASE reject_gamma
    EXPECT "Roe: gamma must be finite and greater than one"
    TIMEOUT 60
    LABELS "numerics;riemann;validation"
    SERIAL
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
