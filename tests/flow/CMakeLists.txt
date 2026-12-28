add_executable(krona_test_flow test_conservative.cpp)
target_link_libraries(krona_test_flow PRIVATE krona_test_harness krona::flow)

krona_add_test(
    NAME flow.conservative
    TARGET krona_test_flow
    LABELS "flow;unit"
    TIMEOUT 120
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
