add_executable(krona_test_turbulence test_turbulence.cpp)
target_link_libraries(krona_test_turbulence PRIVATE
    krona_test_harness krona::transport_turbulence krona::transport_balance
    krona::transport_diffusion krona::transport_properties krona::warnings)

foreach(case IN ITEMS kinematics formulation coefficients assembly diagnostics)
    krona_add_test(
        NAME "transport.turbulence.${case}"
        TARGET krona_test_turbulence
        CASE "${case}"
        LABELS "transport;turbulence"
        TIMEOUT 90
        SERIAL)
endforeach()

krona_add_expect_failure_test(
    NAME "transport.turbulence.reject_state"
    TARGET krona_test_turbulence
    CASE "reject_state"
    EXPECT "Scalar: invalid distance, value or gradient"
    REQUIRE_FATAL_PREFIX "[KRONA fatal]"
    LABELS "transport;turbulence;validation"
    TIMEOUT 60
    SERIAL)
