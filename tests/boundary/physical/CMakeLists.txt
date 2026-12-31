# Physical boundary suites cover models, characteristic closures, thermal laws, and profiles.
add_executable(krona_test_physical_boundary test_boundary.cpp)
target_link_libraries(krona_test_physical_boundary PRIVATE
    krona_test_harness krona::boundary_physical krona::boundary_scalar)
target_compile_definitions(krona_test_physical_boundary PRIVATE
    "KRONA_PHYSICAL_TEST_DATA=\"${CMAKE_CURRENT_SOURCE_DIR}/data/bc.toml\"")

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Physical boundary tests require an MPI launcher")
endif()

foreach(case IN ITEMS thermodynamics walls evaluate incompressible thermal_liquid extension characteristics
                      supersonic_outlet relations visitation configuration empty custom distributed)
    set(ranks 1)
    if(case STREQUAL "distributed")
        set(ranks 2)
    endif()
    krona_add_test(
        NAME "boundary.physical.${case}"
        TARGET krona_test_physical_boundary
        CASE "${case}"
        RANKS "${ranks}"
        LABELS "boundary;physical;numerical"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

add_executable(krona_test_physical_far_field test_far_field.cpp)
target_link_libraries(krona_test_physical_far_field PRIVATE
    krona_test_harness krona::boundary_physical krona::riemann krona::transport_viscous)

foreach(case IN ITEMS characteristics inviscid viscous)
    krona_add_test(
        NAME "boundary.physical.far_field.${case}"
        TARGET krona_test_physical_far_field
        CASE "${case}"
        LABELS "boundary;physical;numerical"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

set(expected_reverse "reverse flow requires explicit backflow data")
set(expected_supersonic "not supersonic in the inward normal direction")
set(expected_direction "inlet direction must point into the domain")
set(expected_choking "total inlet choked")
set(expected_no_temperature "isothermal wall requires a temperature field")
set(expected_no_characteristics "pressure outlet requires a characteristic policy")
set(expected_missing_law "heat-flux wall requires an explicit flux law")
set(expected_missing_binding "missing condition on a labelled patch")
set(expected_conflict "scalar.temperature conflicts")
set(expected_unknown "unsupported physical type")
set(expected_typo "unexpected key")
set(expected_duplicate "duplicate patch_id")
set(expected_name "patch name does not match")
set(expected_short_field "invalid or undersized primitive component")
set(expected_short_correction "gradient extent is too short")

foreach(case IN ITEMS reverse supersonic direction choking no_temperature no_characteristics
                      missing_law missing_binding conflict unknown typo duplicate name short_field short_correction)
    krona_add_expect_failure_test(
        NAME "boundary.physical.reject_${case}"
        TARGET krona_test_physical_boundary
        CASE "reject_${case}"
        EXPECT "${expected_${case}}"
        TIMEOUT 60
        LABELS "boundary;physical;contract"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# Profile tests also verify unused thermal parameters stay unread in mechanical paths.
add_executable(krona_test_physical_profiles test_profiles.cpp)
target_link_libraries(krona_test_physical_profiles PRIVATE krona_test_harness krona::boundary_physical)

foreach(case IN ITEMS walls arrays heat_flux liquid factories shared lambda mechanical_projection once empty distributed)
    set(ranks 1)
    if(case STREQUAL "distributed")
        set(ranks 2)
    endif()
    krona_add_test(
        NAME "boundary.physical.profiles.${case}"
        TARGET krona_test_physical_profiles
        CASE "${case}"
        RANKS "${ranks}"
        LABELS "boundary;physical;profiles"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

foreach(ranks IN ITEMS 1 2)
    krona_add_test(
        NAME "boundary.physical.profiles.tabulated.np${ranks}"
        TARGET krona_test_physical_profiles
        CASE tabulated
        RANKS "${ranks}"
        LABELS "boundary;physical;profiles"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
    set_tests_properties("boundary.physical.profiles.tabulated.np${ranks}" PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endforeach()

krona_add_test(
    NAME boundary.physical.profiles.far_field_config
    TARGET krona_test_physical_profiles
    CASE far_field_config
    LABELS "boundary;physical;profiles"
    TIMEOUT 120
    SERIAL
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
set_tests_properties(boundary.physical.profiles.far_field_config PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

set(expected_invalid_profile "invalid sampled parameter or direction")
set(expected_invalid_direction "invalid sampled parameter or direction")
set(expected_dirty "call finalize()")
set(expected_short_array "extent must equal the local patch face count")
set(expected_wrong_range "patch range mismatch")
set(expected_missing_law "heat-flux wall requires an explicit flux law")
set(expected_incompatible "VelocityInlet currently targets incompressible flow")
set(expected_interior "invalid interior primitive state")
set(expected_output "unrepresentable primitive output")
set(expected_checked_custom "invalid face or exterior primitive state")
set(expected_backflow "incompatible characteristic or backflow data")

foreach(case IN ITEMS invalid_profile invalid_direction dirty short_array wrong_range missing_law
                      incompatible interior output checked_custom backflow)
    krona_add_expect_failure_test(
        NAME "boundary.physical.profiles.reject_${case}"
        TARGET krona_test_physical_profiles
        CASE "${case}"
        EXPECT "${expected_${case}}"
        TIMEOUT 60
        LABELS "boundary;physical;profiles;contract"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
