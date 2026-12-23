add_executable(krona_test_reconstruction_quadratic test_quadratic.cpp)
target_link_libraries(krona_test_reconstruction_quadratic
    PRIVATE krona_test_harness krona::reconstruction_mesh krona::mesh_host)
foreach(case IN ITEMS moments exactness convergence fallback imported_samples)
    krona_reconstruction_test("quadratic_${case}" krona_test_reconstruction_quadratic 1)
endforeach()

add_executable(krona_test_reconstruction_quadratic_mpi test_mpi.cpp)
target_link_libraries(krona_test_reconstruction_quadratic_mpi
    PRIVATE krona_test_harness krona::reconstruction_mesh krona::mesh_host krona::halo)
krona_reconstruction_test(quadratic_mpi krona_test_reconstruction_quadratic_mpi 2)
