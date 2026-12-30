add_executable(krona_test_rans test_coupling.cpp)
target_link_libraries(krona_test_rans PRIVATE
    krona_test_harness krona::solver_incompressible krona::solver_turbulence)

foreach(case IN ITEMS steady transient channel)
    foreach(ranks IN ITEMS 1 2)
        krona_add_test(
            NAME "solvers.turbulence.${case}.mpi${ranks}"
            TARGET krona_test_rans
            CASE "${case}"
            RANKS ${ranks}
            LABELS "solvers;turbulence;mpi"
            TIMEOUT 120
            SERIAL)
    endforeach()
endforeach()

set(reject_cases reject_distance reject_tags reject_time)
set(reject_messages "attach wall distance" "coupled MPI tags" "coupled time scheme")
foreach(case message IN ZIP_LISTS reject_cases reject_messages)
    krona_add_expect_failure_test(
        NAME "solvers.turbulence.${case}"
        TARGET krona_test_rans
        CASE "${case}"
        EXPECT "${message}"
        REQUIRE_FATAL_PREFIX "[KRONA fatal]"
        LABELS "solvers;turbulence;validation"
        TIMEOUT 60
        SERIAL)
endforeach()
