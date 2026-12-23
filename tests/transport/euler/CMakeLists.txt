# Euler module cases cover flux conservation, boundary coupling and explicit MPI publication.
add_executable(krona_test_euler test_euler.cpp)
target_link_libraries(krona_test_euler PRIVATE
    krona_test_harness krona::execution krona::mpi krona::boundary_physical krona::riemann)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Euler tests require an MPI launcher")
endif()
foreach(case IN ITEMS profiled_walls profiled_inlet uniform split_additive affine reconstruction_fallback walls layouts partition_algebra custom_time empty prepared_profile unlabelled eos_domain geometry)
    krona_add_test(
        NAME "transport.euler.${case}"
        TARGET krona_test_euler
        CASE "${case}"
        LABELS "transport;euler"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
# Repeat interface-orientation and conservation checks across MPI partitions.
foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.euler.mpi${ranks}"
        TARGET krona_test_euler
        CASE distributed
        RANKS "${ranks}"
        LABELS "transport;euler;mpi"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
set(cases alias state boundary)
set(messages "input/output alias is unsupported" "invalid cell thermodynamic state" "invalid exterior boundary state")
foreach(i RANGE 0 2)
    list(GET cases ${i} case)
    list(GET messages ${i} expected)
    krona_add_expect_failure_test(
        NAME "transport.euler.reject_${case}"
        TARGET krona_test_euler
        CASE "reject_${case}"
        EXPECT "${expected}"
        TIMEOUT 60
        LABELS "transport;euler;validation"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

add_executable(krona_test_euler_quadrature test_quadrature.cpp)
target_link_libraries(krona_test_euler_quadrature PRIVATE
    krona_test_harness krona::transport_euler krona::face_quadrature)
foreach(ranks IN ITEMS 1 2 3)
    krona_add_test(
        NAME "transport.euler.quadrature_mpi${ranks}"
        TARGET krona_test_euler_quadrature
        CASE quadrature
        RANKS "${ranks}"
        LABELS "transport;euler"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

if(NOT KRONA_LINALG_BACKEND STREQUAL "NONE")
    add_executable(krona_test_euler_jacobian test_jacobian.cpp)
    target_link_libraries(krona_test_euler_jacobian PRIVATE krona_test_harness krona::transport_euler krona::linalg)
    foreach(ranks IN ITEMS 1 2)
        krona_add_test(
            NAME "transport.euler.jacobian_mpi${ranks}"
            TARGET krona_test_euler_jacobian
            RANKS "${ranks}"
            LABELS "transport;euler"
            TIMEOUT 120
            SERIAL
            ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
    endforeach()
endif()

