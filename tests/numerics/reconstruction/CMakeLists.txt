add_executable(krona_test_reconstruction test_core.cpp)
target_link_libraries(krona_test_reconstruction PRIVATE krona_test_harness krona::reconstruction)

add_executable(krona_test_reconstruction_mesh test_mesh.cpp)
target_link_libraries(krona_test_reconstruction_mesh
    PRIVATE krona_test_harness krona::reconstruction_mesh krona::halo)

function(krona_reconstruction_test case target ranks)
    krona_add_test(
        NAME "numerics.reconstruction.${case}"
        TARGET "${target}"
        CASE "${case}"
        RANKS "${ranks}"
        LABELS "numerics;reconstruction"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endfunction()

foreach(case IN ITEMS prepared_stencils coupled_limiter schemes)
    krona_reconstruction_test("${case}" krona_test_reconstruction 1)
endforeach()
krona_reconstruction_test(mesh krona_test_reconstruction_mesh 1)
krona_reconstruction_test(distributed krona_test_reconstruction_mesh 2)

add_executable(krona_test_reconstruction_schemes test_schemes.cpp)
target_link_libraries(krona_test_reconstruction_schemes PRIVATE krona_test_harness krona::reconstruction_mesh krona::halo)
foreach(case IN ITEMS first_order affine tvd darwish bounds venkat coupling ranges quick
                      quadratic convergence mesh_affine misuse outflow_limiter)
    krona_reconstruction_test("${case}" krona_test_reconstruction_schemes 1)
endforeach()
krona_reconstruction_test(mpi2 krona_test_reconstruction_schemes 2)

add_executable(krona_test_reconstruction_packs test_packs.cpp)
target_link_libraries(krona_test_reconstruction_packs PRIVATE krona_test_harness krona::reconstruction)
foreach(case IN ITEMS gradient_packs mixed_factors requirements)
    krona_reconstruction_test("${case}" krona_test_reconstruction_packs 1)
endforeach()

# Reject malformed inputs with a diagnostic specific to the failed contract.
function(krona_reconstruction_reject case target diagnostic)
    krona_add_expect_failure_test(
        NAME "numerics.reconstruction.reject_${case}"
        TARGET "${target}"
        CASE "reject_${case}"
        EXPECT "${diagnostic}"
        TIMEOUT 45
        LABELS "numerics;reconstruction;contract"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endfunction()

krona_reconstruction_reject(short_stencil krona_test_reconstruction "Reconstruction: value extent is too short")
krona_reconstruction_reject(range krona_test_reconstruction_schemes "Reconstruction: invalid cell range")
krona_reconstruction_reject(output krona_test_reconstruction_schemes "Reconstruction: output extent is too short")
krona_reconstruction_reject(gradient krona_test_reconstruction_schemes "Reconstruction: gradient extent is too short")
krona_reconstruction_reject(quick_extent krona_test_reconstruction_schemes "Reconstruction: value extent is too short")
krona_reconstruction_reject(moment krona_test_reconstruction_packs "Reconstruction: moment extent is too short")
krona_reconstruction_reject(hessian krona_test_reconstruction_packs "Reconstruction: Hessian extent is too short")

add_subdirectory(quadratic)
