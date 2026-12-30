add_executable(krona_test_mesh_host test_mesh.cpp)
target_link_libraries(krona_test_mesh_host PRIVATE krona_test_harness_host krona::mesh_host)

# Four ranks exceed the three-cube and two-cell extrusion fixtures.
foreach(ranks IN ITEMS 1 2 4)
    foreach(case IN ITEMS topology batching unlabelled migration unequal_ownership geometry
                          geometry_scales reordering auxiliary_connectivity auxiliary_geometry
                          wall_distance extrusion empty)
        krona_add_test(
            NAME "mesh.host.${case}.np${ranks}"
            TARGET krona_test_mesh_host
            CASE "${case}"
            RANKS "${ranks}"
            LABELS "mesh;host;mpi"
            TIMEOUT 180
            SERIAL)
    endforeach()
endforeach()

set(expected_nonmanifold "Non-manifold face")
set(expected_internal_boundary "Boundary element matches an interior face")
set(expected_inverted "Nonpositive or nonfinite cell geometry")
set(expected_permutation "Owned-cell permutation is not a bijection")
set(expected_halo "Halo receive references a non-ghost cell")
foreach(case IN ITEMS nonmanifold internal_boundary inverted permutation halo)
    krona_add_expect_failure_test(
        NAME "mesh.host.reject_${case}"
        TARGET krona_test_mesh_host
        CASE "reject_${case}"
        EXPECT "${expected_${case}}"
        RANKS 2
        TIMEOUT 40
        LABELS "mesh;host;contract")
endforeach()

add_executable(krona_test_wall_distance test_wall_distance.cpp)
target_link_libraries(krona_test_wall_distance PRIVATE krona_test_harness_host krona::mesh_host)
foreach(ranks IN ITEMS 1 2 3 4)
    foreach(case IN ITEMS planes features exhaustive batches unlabelled)
        krona_add_test(
            NAME "mesh.host.geometric_wall_distance.${case}.np${ranks}"
            TARGET krona_test_wall_distance
            CASE "${case}"
            RANKS "${ranks}"
            LABELS "mesh;host;mpi"
            TIMEOUT 60
            SERIAL)
    endforeach()
endforeach()
