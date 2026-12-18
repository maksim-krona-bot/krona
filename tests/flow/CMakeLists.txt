add_executable(krona_test_flow test_conservative.cpp)
target_link_libraries(krona_test_flow PRIVATE krona_test_support krona::flow)

add_test(NAME flow.conservative
    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1
        ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:krona_test_flow>" ${MPIEXEC_POSTFLAGS})
set_tests_properties(flow.conservative PROPERTIES
    LABELS "flow;unit" TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")

if(TARGET krona_flow_solver AND KRONA_LINALG_BACKEND STREQUAL "TRILINOS")
    add_executable(krona_test_flow_application_fixture application_fixture.cpp)
    target_link_libraries(krona_test_flow_application_fixture PRIVATE
        krona_test_support krona::mesh_io krona::solver_fields)

    add_test(NAME flow.transient_application
        COMMAND "${CMAKE_COMMAND}"
            "-DAPP=$<TARGET_FILE:krona_flow_solver>"
            "-DFIXTURE=$<TARGET_FILE:krona_test_flow_application_fixture>"
            "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/transient_application"
            "-DMPIEXEC_EXECUTABLE=${MPIEXEC_EXECUTABLE}"
            "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
            "-DMPIEXEC_PREFLAGS=${MPIEXEC_PREFLAGS}"
            "-DMPIEXEC_POSTFLAGS=${MPIEXEC_POSTFLAGS}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/transient_application.cmake")
    set_tests_properties(flow.transient_application PROPERTIES
        LABELS "flow;integration" TIMEOUT 120 PROCESSORS 2 RUN_SERIAL TRUE
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
