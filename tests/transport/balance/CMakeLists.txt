add_executable(krona_test_balance test_balance.cpp)
target_link_libraries(krona_test_balance PRIVATE krona_test_harness krona::transport_balance)

foreach(case IN ITEMS exchange flux duplicate empty)
    krona_add_test(
        NAME "transport.balance.${case}"
        TARGET krona_test_balance
        CASE "${case}"
        LABELS "transport;balance"
        TIMEOUT 90
        SERIAL)
endforeach()
foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.balance.mpi${ranks}"
        TARGET krona_test_balance
        CASE distributed
        RANKS "${ranks}"
        LABELS "transport;balance;mpi"
        TIMEOUT 90
        SERIAL)
endforeach()

set(cases subblock rhs_range source_nan flux_short bad_entry)
set(messages "subblock exceeds" "invalid RHS layout" "source density must be finite"
             "invalid component extent" "invalid geometry, flux, entry")
foreach(i RANGE 0 4)
    list(GET cases ${i} case)
    list(GET messages ${i} message)
    krona_add_expect_failure_test(
        NAME "transport.balance.reject_${case}"
        TARGET krona_test_balance
        CASE "${case}"
        EXPECT "${message}"
        LABELS "transport;balance;contract"
        TIMEOUT 45
        SERIAL)
endforeach()
