add_executable(krona_test_diagnostics test_diagnostics.cpp)
target_link_libraries(krona_test_diagnostics PRIVATE krona_test_harness krona::diagnostics)

foreach(case IN ITEMS status device_errors)
    krona_add_test(
        NAME "diagnostics.${case}"
        TARGET krona_test_diagnostics
        CASE "${case}"
        LABELS "diagnostics;unit"
        TIMEOUT 60)
endforeach()
