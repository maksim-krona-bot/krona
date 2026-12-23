add_executable(krona_test_solver_fields test_solver_fields.cpp)
target_link_libraries(krona_test_solver_fields
    PRIVATE krona_test_harness_host krona::solver_fields krona::mesh_io)

foreach(ranks IN ITEMS 1 4)
    krona_add_test(
        NAME "io.solver_fields.roundtrip.np${ranks}"
        TARGET krona_test_solver_fields
        CASE roundtrip
        RANKS "${ranks}"
        LABELS "io;mpi"
        TIMEOUT 60)
endforeach()
