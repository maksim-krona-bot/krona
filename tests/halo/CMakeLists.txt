# All exchange cases use the shared MPI/Kokkos test harness.
add_executable(krona_test_halo test_halo.cpp)
target_link_libraries(krona_test_halo PRIVATE krona_test_harness krona::halo)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Halo tests require an MPI launcher")
endif()

foreach(case IN ITEMS loopback roundtrip multi_peer one_way isolated integer selected pack)
    # Loopback needs one rank; multi-peer and isolated cases need three; others need two.
    set(ranks 2)
    if(case STREQUAL "loopback")
        set(ranks 1)
    elseif(case STREQUAL "multi_peer" OR case STREQUAL "isolated")
        set(ranks 3)
    endif()
    krona_add_test(
        NAME "halo.${case}"
        TARGET krona_test_halo
        CASE "${case}"
        RANKS "${ranks}"
        LABELS "halo;mpi"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
