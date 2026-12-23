# Property-law tests compare analytic coefficients, scalar types and device evaluation.
add_executable(krona_test_transport_properties test_properties.cpp)
target_link_libraries(krona_test_transport_properties PRIVATE
    krona_test_harness krona::transport_properties krona::thermodynamics)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Transport property tests require an MPI launcher")
endif()

foreach(case IN ITEMS constants sutherland prandtl custom precision invalid_states eos device)
    krona_add_test(
        NAME "transport.properties.${case}"
        TARGET krona_test_transport_properties
        CASE "${case}"
        LABELS "transport;properties"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# Configuration errors and exceptions in user validators must produce diagnosed fatal exits.
set(cases mu k cp pr sutherland_mu sutherland_temperature sutherland_shift custom_viscosity custom_cp)
set(messages
    "constant dynamic viscosity must be finite and nonnegative"
    "constant thermal conductivity must be finite and nonnegative"
    "constant cp must be finite and positive"
    "Prandtl number must be finite and positive"
    "Sutherland requires finite mu_ref>0, T_ref>0 and S>=0"
    "Sutherland requires finite mu_ref>0, T_ref>0 and S>=0"
    "Sutherland requires finite mu_ref>0, T_ref>0 and S>=0"
    "custom viscosity validation failed"
    "custom heat capacity validation failed")
list(LENGTH cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET cases "${i}" case)
    list(GET messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "transport.properties.reject_${case}"
        TARGET krona_test_transport_properties
        CASE "reject_${case}"
        EXPECT "${expected}"
        REQUIRE_FATAL_PREFIX "[KRONA fatal]"
        TIMEOUT 60
        LABELS "transport;properties;validation"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
