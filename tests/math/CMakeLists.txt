add_executable(krona_test_math test_math.cpp)
target_link_libraries(krona_test_math PRIVATE krona_test_harness krona::math)

foreach(case IN ITEMS vector matrix matrix5 tensor inverse inverse_failure precision scale kernel)
    krona_add_test(
        NAME "math.${case}"
        TARGET krona_test_math
        CASE "${case}"
        LABELS "math;unit"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# The public math headers require only Kokkos, with no KRONA runtime/config/MPI dependency.
add_executable(krona_test_host_math test_host_math.cpp)
target_link_libraries(krona_test_host_math PRIVATE krona::math)
krona_add_test(
    NAME math.host_without_runtime
    TARGET krona_test_host_math
    NO_MPI
    LABELS "math;unit"
    TIMEOUT 30)
