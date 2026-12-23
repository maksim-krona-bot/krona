# Manager registration, field views, storage, and host snapshots.
add_executable(krona_test_fields test_fields.cpp)
target_link_libraries(krona_test_fields PRIVATE krona_test_harness krona::fields)

foreach(case IN ITEMS registry soa transfers tensor empty fill_types aos extended storage)
    krona_add_test(
        NAME "fields.${case}"
        TARGET krona_test_fields
        CASE "${case}"
        LABELS "fields;unit"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# Field/DOF round-trips cover both layouts, exact scalar types, and empty prefixes.
add_executable(krona_test_field_transfer test_transfer.cpp)
target_link_libraries(krona_test_field_transfer PRIVATE krona_test_harness krona::fields)

foreach(case IN ITEMS left right types empty)
    krona_add_test(
        NAME "fields.transfer.${case}"
        TARGET krona_test_field_transfer
        CASE "${case}"
        LABELS "fields;unit"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# Invalid transfers must fail with the expected diagnostic, not just a nonzero exit.
foreach(case IN ITEMS mismatch short_input short_output)
    if(case STREQUAL "mismatch")
        set(diagnostic "field pack/DOF size mismatch")
    else()
        set(diagnostic "field is shorter")
    endif()
    krona_add_expect_failure_test(
        NAME "fields.transfer.reject_${case}"
        TARGET krona_test_field_transfer
        CASE "${case}"
        EXPECT "${diagnostic}"
        TIMEOUT 30
        LABELS "fields;contract"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

# Borrowed packs cover mixed types, constness, extents, strides, and nesting.
add_executable(krona_test_field_pack test_pack.cpp)
target_link_libraries(krona_test_field_pack PRIVATE krona_test_harness krona::fields)

foreach(case IN ITEMS fields mixed const extents strided nested)
    krona_add_test(
        NAME "fields.pack.${case}"
        TARGET krona_test_field_pack
        CASE "${case}"
        LABELS "fields;unit"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
