add_executable(krona_test_solver_fields test_solver_fields.cpp)
target_link_libraries(krona_test_solver_fields
    PRIVATE krona_test_support_host_only krona::solver_fields krona::mesh_io)

foreach(ranks IN ITEMS 1 4)
    set(name "io.solver_fields.roundtrip.np${ranks}")
    add_test(NAME "${name}"
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${ranks}"
            ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:krona_test_solver_fields>" ${MPIEXEC_POSTFLAGS} roundtrip)
    set_tests_properties("${name}" PROPERTIES LABELS "io;mpi" PROCESSORS "${ranks}" TIMEOUT 60)
endforeach()
