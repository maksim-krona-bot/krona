add_executable(krona_test_mesh_device test_mesh.cpp)
target_link_libraries(krona_test_mesh_device PRIVATE krona_test_harness krona::mesh_device)

# This suite exercises selected views and kernels in the configured execution space.
foreach(case IN ITEMS selection geometry ownership halo_plan auxiliary empty
                      transfer auxiliary_contracts validation halo_validation)
    krona_add_test(
        NAME "mesh.device.${case}"
        TARGET krona_test_mesh_device
        CASE "${case}"
        LABELS "mesh;device;unit"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
