# Native-entry convection tests exercise assembly without a Trilinos dependency.
add_executable(krona_test_convection_core test_operator.cpp fixture.hpp)
target_link_libraries(krona_test_convection_core PRIVATE krona_test_harness krona::transport_scalar_convection krona::transport_scalar_diffusion krona::halo)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Convection core tests require an MPI launcher")
endif()
foreach(case IN ITEMS upwind linear tvd muscl float_storage duplicate empty_rank empty minimal patch_values unlabelled unused_inputs split_ranges quadrature)
    krona_add_test(
        NAME "transport.scalar.convection.core.${case}"
        TARGET krona_test_convection_core
        CASE "${case}"
        TIMEOUT 60
        SERIAL)
endforeach()
# Exercise real interface donors, empty ranks and duplicate-face accumulation.
foreach(ranks IN ITEMS 2 3)
    foreach(case IN ITEMS linear tvd patch_values unlabelled unused_inputs empty_rank empty duplicate split_ranges)
        krona_add_test(
            NAME "transport.scalar.convection.core.mpi${ranks}.${case}"
            TARGET krona_test_convection_core
            CASE "${case}"
            RANKS "${ranks}"
            TIMEOUT 90
            SERIAL)
    endforeach()
endforeach()
set(cases missing_inflow bad_profile null_comm missing_faces invalid_range)
set(messages "missing or nonfinite inflow value" "missing or nonfinite inflow value" "null communicator" "invalid face geometry or cell-face incidence" "invalid inner face range")
foreach(i RANGE 0 4)
    list(GET cases ${i} case)
    list(GET messages ${i} expected)
    krona_add_expect_failure_test(
        NAME "transport.scalar.convection.core.reject_${case}"
        TARGET krona_test_convection_core
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 45
        SERIAL)
endforeach()
