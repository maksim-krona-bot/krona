add_executable(krona_test_acoustic_state test_acoustic_state.cpp)
target_link_libraries(krona_test_acoustic_state PRIVATE krona_test_harness krona::thermodynamics)

add_test(NAME thermodynamics.acoustic_state
    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1
        ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:krona_test_acoustic_state>" ${MPIEXEC_POSTFLAGS})
set_tests_properties(thermodynamics.acoustic_state PROPERTIES
    LABELS "thermodynamics;unit" TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")

add_executable(krona_test_thermodynamics test_thermodynamics.cpp)
target_link_libraries(krona_test_thermodynamics PRIVATE krona_test_harness krona::thermodynamics)

foreach(case IN ITEMS ideal_gas acoustic_recovery acoustic_rejection constant_density)
    krona_add_test(
        NAME "thermodynamics.${case}"
        TARGET krona_test_thermodynamics
        CASE "${case}"
        LABELS "thermodynamics;unit"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

set(expected_bad_gamma "IdealGas: require finite gamma>1")
set(expected_bad_constant_density "ConstantDensity: density must be finite and positive")
set(expected_bad_thermal_capacity "ThermalConstantDensity: require positive heat capacity and reference temperature")

foreach(case IN ITEMS bad_gamma bad_constant_density bad_thermal_capacity)
    krona_add_expect_failure_test(
        NAME "thermodynamics.reject_${case}"
        TARGET krona_test_thermodynamics
        CASE "reject_${case}"
        EXPECT "${expected_${case}}"
        TIMEOUT 60
        LABELS "thermodynamics;contract"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
