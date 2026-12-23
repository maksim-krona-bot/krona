add_executable(krona_test_acoustic_state test_acoustic_state.cpp)
target_link_libraries(krona_test_acoustic_state PRIVATE krona_test_harness krona::thermodynamics)

krona_add_test(
    NAME thermodynamics.acoustic_state
    TARGET krona_test_acoustic_state
    LABELS "thermodynamics;unit"
    TIMEOUT 120
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
