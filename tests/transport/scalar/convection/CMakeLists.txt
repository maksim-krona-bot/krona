# Algebra integration checks convection entries, deferred corrections and composed solves.
add_executable(krona_test_scalar_convection test_convection.cpp)
target_link_libraries(krona_test_scalar_convection PRIVATE krona_test_harness krona::transport_scalar krona::linalg)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Scalar convection tests require an MPI launcher")
endif()

foreach(case IN ITEMS upwind linear tvd muscl strided_float limiting zero_flux inflow face_inputs patch_profiles profile_fallback profile_unlabelled divergent bsr additive quick quadratic frozen_system empty)
    krona_add_test(
        NAME "transport.scalar.convection.${case}"
        TARGET krona_test_scalar_convection
        CASE "${case}"
        TIMEOUT 120
        SERIAL)
endforeach()
foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.scalar.convection.mpi${ranks}"
        TARGET krona_test_scalar_convection
        CASE distributed
        RANKS "${ranks}"
        TIMEOUT 180
        SERIAL)
endforeach()

set(cases mass_flux inflow short_flux short_inflow long_inflow unknown_patch foreign_range profile_nan short_gradient short_factors component reconstruction in_place pending overflow underflow batch time)
set(expected "mass flux must be finite" "missing or nonfinite inflow value"
    "invalid component extent or storage" "extent must equal the local patch face count"
    "extent must equal the local patch face count" "unknown patch ID"
    "patch range mismatch" "missing or nonfinite inflow value"
    "gradient extent is too short" "factor extent is too short"
    "invalid reconstruction component" "invalid reconstructed increment" "in-place residual"
    "call begin_async" "nonfinite or unrepresentable" "nonfinite or unrepresentable"
    "source density must be finite" "time must be finite")
list(LENGTH cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET cases "${i}" name)
    list(GET expected "${i}" diagnostic)
    krona_add_expect_failure_test(
        NAME "transport.scalar.convection.reject_${name}"
        TARGET krona_test_scalar_convection
        CASE "reject_${name}"
        EXPECT "${diagnostic}"
        TIMEOUT 45
        SERIAL)
endforeach()
