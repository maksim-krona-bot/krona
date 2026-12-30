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

add_executable(krona_test_sa_neg test_sa_neg.cpp)
target_link_libraries(krona_test_sa_neg PRIVATE
    krona_test_harness krona::transport_turbulence krona::warnings)

foreach(case IN ITEMS positive negative zero rotation jacobian conservative inputs device)
    krona_add_test(
        NAME "transport.turbulence.sa_neg.${case}"
        TARGET krona_test_sa_neg
        CASE "${case}"
        LABELS "transport;turbulence;sa_neg"
        TIMEOUT 90
        SERIAL)
endforeach()

add_executable(krona_test_turbulence_boundary test_boundary.cpp)
target_link_libraries(krona_test_turbulence_boundary PRIVATE
    krona_test_harness krona::transport_turbulence_boundary krona::transport_scalar_diffusion
    krona::transport_incompressible krona::mesh_host)

foreach(case IN ITEMS faces fluxes profiles open temperature)
    krona_add_test(
        NAME "transport.turbulence.boundary.${case}"
        TARGET krona_test_turbulence_boundary
        CASE "${case}"
        LABELS "transport;turbulence;boundary"
        TIMEOUT 90
        SERIAL)
endforeach()

foreach(case IN ITEMS faces fluxes)
    krona_add_test(
        NAME "transport.turbulence.boundary.${case}.mpi2"
        TARGET krona_test_turbulence_boundary
        CASE "${case}"
        RANKS 2
        LABELS "transport;turbulence;boundary;mpi"
        TIMEOUT 90
        SERIAL)
endforeach()

set(reject_cases reject_inlet reject_missing reject_reverse reject_range)
set(reject_messages
    "missing inlet or far-field value"
    "missing or nonfinite inflow value"
    "missing or nonfinite inflow value"
    "patch range mismatch")
foreach(case message IN ZIP_LISTS reject_cases reject_messages)
    krona_add_expect_failure_test(
        NAME "transport.turbulence.boundary.${case}"
        TARGET krona_test_turbulence_boundary
        CASE "${case}"
        EXPECT "${message}"
        REQUIRE_FATAL_PREFIX "[KRONA fatal]"
        LABELS "transport;turbulence;boundary;validation"
        TIMEOUT 60
        SERIAL)
endforeach()

add_executable(krona_test_sa_setup test_setup.cpp)
target_link_libraries(krona_test_sa_setup PRIVATE
    krona_test_harness krona::transport_turbulence krona::transport_incompressible_config krona::warnings)

foreach(case IN ITEMS wall_units configuration)
    krona_add_test(
        NAME "transport.turbulence.setup.${case}"
        TARGET krona_test_sa_setup
        CASE "${case}"
        LABELS "transport;turbulence"
        TIMEOUT 60
        SERIAL)
endforeach()

set(setup_failures reject_model reject_viscosity reject_restart reject_tags reject_disabled)
set(setup_messages "model must be sa_neg" "requires positive flow.transport.dynamic_viscosity"
    "mutually exclusive" "tags must not overlap" "nu_tilde settings require")
foreach(case message IN ZIP_LISTS setup_failures setup_messages)
    krona_add_expect_failure_test(
        NAME "transport.turbulence.setup.${case}"
        TARGET krona_test_sa_setup
        CASE "${case}"
        EXPECT "${message}"
        REQUIRE_FATAL_PREFIX "[KRONA fatal]"
        LABELS "transport;turbulence;validation"
        TIMEOUT 60
        SERIAL)
endforeach()
