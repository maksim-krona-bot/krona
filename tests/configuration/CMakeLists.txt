# Exercise parsing in a process with no MPI runtime or Kokkos initialization.
add_executable(krona_test_configuration test_document.cpp)
target_link_libraries(krona_test_configuration PRIVATE krona::configuration krona::warnings)
foreach(case IN ITEMS sections values errors files)
    krona_add_test(NAME "configuration.${case}" TARGET krona_test_configuration
        CASE "${case}" LABELS "configuration" NO_MPI)
endforeach()

configure_file(input.toml input.toml COPYONLY)
add_executable(krona_test_configuration_mpi test_file.cpp)
target_link_libraries(krona_test_configuration_mpi PRIVATE krona_test_harness_host krona::build_config krona::configuration_mpi)
krona_add_test(NAME configuration.broadcast TARGET krona_test_configuration_mpi
    CASE broadcast RANKS 2 LABELS "configuration;mpi")
krona_add_expect_failure_test(NAME configuration.missing_file TARGET krona_test_configuration_mpi
    CASE missing_file RANKS 2 EXPECT "cannot open" REQUIRE_FATAL_PREFIX "[KRONA fatal]"
    LABELS "configuration;mpi;validation")
