# Temporal tests cover coefficients, additive updates, precision and empty ownership.
add_executable(krona_test_scalar_transient test_transient.cpp test_helpers.hpp)
target_link_libraries(krona_test_scalar_transient PRIVATE krona_test_harness krona::transport_transient)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Scalar transient tests require an MPI launcher")
endif()

foreach(case IN ITEMS coefficients additive conservation strided order empty blocks one_layer_history mass_precision precision_selection custom_mass empty_rank)
    krona_add_test(
        NAME "transport.scalar.transient.${case}"
        TARGET krona_test_scalar_transient
        CASE "${case}"
        TIMEOUT 120
        SERIAL)
endforeach()

foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.scalar.transient.mpi${ranks}"
        TARGET krona_test_scalar_transient
        RANKS "${ranks}"
        TIMEOUT 180
        SERIAL)
endforeach()

# Reject invalid physical inputs, missing status setup and unrepresentable contributions.
set(cases bad_mass bad_state bad_entry overflow not_started
    zero_step negative_previous_step coefficient_overflow invalid_product standalone_bad_diagonal)
set(diagnostics "cell mass must be finite and positive" "time-layer values must be finite"
    "nonfinite or unrepresentable" "nonfinite or unrepresentable" "call begin_async"
    "Time derivative: time step must be finite and positive"
    "Time derivative: time step must be finite and positive"
    "Time derivative: unrepresentable coefficient" "cell mass must be finite and positive"
    "nonfinite or unrepresentable")
list(LENGTH cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET cases "${i}" case)
    list(GET diagnostics "${i}" diagnostic)
    krona_add_expect_failure_test(
        NAME "transport.scalar.transient.reject_${case}"
        TARGET krona_test_scalar_transient
        CASE "${case}"
        EXPECT "${diagnostic}"
        TIMEOUT 45
        SERIAL)
endforeach()

# Native integration is optional; the core suite above has no Trilinos dependency.
if(NOT KRONA_LINALG_BACKEND STREQUAL "NONE")
    add_executable(krona_test_scalar_transient_native test_native.cpp test_helpers.hpp)
    target_link_libraries(krona_test_scalar_transient_native PRIVATE krona_test_harness krona::transport_transient krona::linalg)
    foreach(ranks IN ITEMS 1 2 3)
        if(ranks EQUAL 1)
            set(test_name "transport.scalar.transient.native")
        else()
            set(test_name "transport.scalar.transient.native.mpi${ranks}")
        endif()
        krona_add_test(
            NAME "${test_name}"
            TARGET krona_test_scalar_transient_native
            CASE native
            RANKS "${ranks}"
            TIMEOUT 120
            SERIAL)
    endforeach()
endif()
