# Manufactured-field cases share the unified MPI/Kokkos test harness.
add_executable(krona_test_gradient test_gradient.cpp)
target_link_libraries(krona_test_gradient PRIVATE krona_test_harness krona::gradient krona::halo)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Gradient tests require an MPI launcher")
endif()

# Only the distributed case needs a value/gradient exchange between two ranks.
foreach(case IN ITEMS constant affine weighted layouts range scale precision degree empty distributed)
    set(ranks 1)
    if(case STREQUAL "distributed")
        set(ranks 2)
    endif()
    krona_add_test(
        NAME "gradient.${case}"
        TARGET krona_test_gradient
        CASE "${case}"
        RANKS "${ranks}"
        LABELS "gradient;numerical"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# A collapsed 3D stencil must fail with the intended least-squares diagnostic.
krona_add_expect_failure_test(
    NAME gradient.singular
    TARGET krona_test_gradient
    CASE singular
    EXPECT "Gradient: singular/ill-conditioned"
    TIMEOUT 60
    LABELS "gradient;numerical"
    SERIAL
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")

# Correction cases cover boundary/interior projections, descriptors and exchanged gradients.
add_executable(krona_test_gradient_correction test_correction.cpp)
target_link_libraries(krona_test_gradient_correction PRIVATE krona_test_harness krona::gradient krona::halo)

foreach(case IN ITEMS boundary interior layouts custom extents distributed)
    set(ranks 1)
    if(case STREQUAL "distributed")
        set(ranks 2)
    endif()
    krona_add_test(
        NAME "gradient.correction.${case}"
        TARGET krona_test_gradient_correction
        CASE "${case}"
        RANKS "${ranks}"
        LABELS "gradient;numerical"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# Contract violations run in child processes so a fatal MPI exit cannot stop CTest.
foreach(case IN ITEMS short component)
    if(case STREQUAL "short")
        set(expected "Gradient correction: gradient extent is too short")
    else()
        set(expected "Gradient correction: component index is out of range")
    endif()
    krona_add_expect_failure_test(
        NAME "gradient.correction.reject_${case}"
        TARGET krona_test_gradient_correction
        CASE "reject_${case}"
        EXPECT "${expected}"
        TIMEOUT 60
        LABELS "gradient;validation"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
