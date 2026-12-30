add_executable(krona_test_nonlinear_scalar test_nonlinear.cpp)
target_link_libraries(krona_test_nonlinear_scalar PRIVATE
    krona_test_harness krona::solver_scalar krona::transport_turbulence_boundary)

foreach(case IN ITEMS steady constrained transient sa_neg sa_backflow deferred legacy)
    krona_add_test(
        NAME "solvers.scalar.nonlinear.${case}"
        TARGET krona_test_nonlinear_scalar
        CASE "${case}"
        LABELS "solvers;scalar;nonlinear"
        TIMEOUT 120
        SERIAL)
endforeach()

foreach(case IN ITEMS steady sa_backflow deferred)
    krona_add_test(
        NAME "solvers.scalar.nonlinear.${case}.mpi2"
        TARGET krona_test_nonlinear_scalar
        CASE "${case}"
        RANKS 2
        LABELS "solvers;scalar;nonlinear;mpi"
        TIMEOUT 120
        SERIAL)
endforeach()

set(reject_cases reject_double_accept reject_slope reject_advance)
set(reject_messages
    "no trial step to accept"
    "source density must be finite"
    "accept the nonlinear step before calling advance")

foreach(case message IN ZIP_LISTS reject_cases reject_messages)
    krona_add_expect_failure_test(
        NAME "solvers.scalar.nonlinear.${case}"
        TARGET krona_test_nonlinear_scalar
        CASE "${case}"
        EXPECT "${message}"
        REQUIRE_FATAL_PREFIX "[KRONA fatal]"
        LABELS "solvers;scalar;nonlinear;validation"
        TIMEOUT 60
        SERIAL)
endforeach()
