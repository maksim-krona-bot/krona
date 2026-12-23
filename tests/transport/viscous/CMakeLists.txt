add_executable(krona_test_viscous_transport test_faces.cpp test_operator.cpp)
target_link_libraries(krona_test_viscous_transport PRIVATE krona_test_harness krona::transport_viscous
    krona::mesh_device krona::thermodynamics)

foreach(case IN ITEMS skew_face inner_jacobian walls outlet_fallback rows)
    krona_add_test(
        NAME "transport.viscous.${case}"
        TARGET krona_test_viscous_transport
        CASE "${case}"
        LABELS "transport;viscous"
        TIMEOUT 120
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

krona_add_test(
    NAME transport.viscous.mpi2
    TARGET krona_test_viscous_transport
    CASE distributed
    RANKS 2
    LABELS "transport;viscous;mpi"
    TIMEOUT 120
    ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
