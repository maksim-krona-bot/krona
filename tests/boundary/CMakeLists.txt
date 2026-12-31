add_subdirectory(configuration)
add_subdirectory(scalar)
add_subdirectory(physical)

add_executable(krona_test_patch_manager test_patch_manager.cpp)
target_link_libraries(krona_test_patch_manager PRIVATE krona_test_harness krona::boundary_scalar_ops)

foreach(ranks IN ITEMS 1 3)
    krona_add_test(
        NAME "boundary.projection.mpi${ranks}"
        TARGET krona_test_patch_manager
        CASE live
        RANKS "${ranks}"
        LABELS "boundary;projection;mpi"
        TIMEOUT 60
        SERIAL)
endforeach()

set(cases dirty missing duplicate range law gradient)
set(messages "call finalize" "did not assign a condition" "assigned more than once"
             "patch range mismatch" "nonfinite parameter, correction or affine relation" "gradient extent is too short")
foreach(i RANGE 0 5)
    list(GET cases ${i} case)
    list(GET messages ${i} message)
    krona_add_expect_failure_test(
        NAME "boundary.projection.reject_${case}"
        TARGET krona_test_patch_manager
        CASE "${case}"
        EXPECT "${message}"
        LABELS "boundary;projection;contract"
        TIMEOUT 45
        SERIAL)
endforeach()
