configure_file(bc.toml bc.toml COPYONLY)

add_executable(krona_test_boundary_configuration test_configuration.cpp)
target_link_libraries(krona_test_boundary_configuration PRIVATE
    krona_test_harness_host krona::boundary_configuration krona::configuration_mpi)

foreach(case IN ITEMS sections parameters invalid_input invalid_mesh unlabelled)
    krona_add_test(NAME "boundary.configuration.${case}" TARGET krona_test_boundary_configuration
        CASE "${case}" LABELS "boundary;configuration" SERIAL)
endforeach()

foreach(ranks IN ITEMS 1 3)
    krona_add_test(NAME "boundary.configuration.match.np${ranks}" TARGET krona_test_boundary_configuration
        CASE match RANKS "${ranks}" LABELS "boundary;configuration;mpi" SERIAL)
endforeach()

add_executable(krona_test_boundary_decoders test_decoders.cpp)
target_link_libraries(krona_test_boundary_decoders PRIVATE
    krona_test_harness_host krona::boundary_physical krona::boundary_scalar)

foreach(case IN ITEMS shared_input invalid_conditions)
    krona_add_test(NAME "boundary.configuration.${case}" TARGET krona_test_boundary_decoders
        CASE "${case}" LABELS "boundary;configuration" SERIAL)
endforeach()
