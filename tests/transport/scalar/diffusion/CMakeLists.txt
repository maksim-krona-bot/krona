# Native-entry diffusion tests compare corrected assembly with direct residuals.
add_executable(krona_test_diffusion_core test_operator.cpp ../../mesh_fixture.hpp)
target_link_libraries(krona_test_diffusion_core PRIVATE krona_test_harness krona::transport_scalar_diffusion krona::halo)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Diffusion core tests require an MPI launcher")
endif()
foreach(case IN ITEMS orthogonal nonorthogonal mixed_profiles float_storage empty duplicate custom_correction uncached weights split_ranges)
    krona_add_test(
        NAME "transport.scalar.diffusion.${case}"
        TARGET krona_test_diffusion_core
        CASE "${case}"
        LABELS "transport;diffusion"
        TIMEOUT 120
        SERIAL)
endforeach()
foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.scalar.diffusion.mpi${ranks}"
        TARGET krona_test_diffusion_core
        RANKS "${ranks}"
        LABELS "transport;diffusion;mpi"
        TIMEOUT 120
        SERIAL)
endforeach()
# Pair each invalid metric, descriptor or coefficient with the diagnostic it must trigger.
set(cases stale_metric stale_weight null_comm short_gradient nan_gradient bad_coefficient bad_profile bad_face_range)
set(messages "normal metrics" "normal metrics" "null communicator"
    "gradient extent is too short" "invalid correction data" "coefficient must be finite and positive" "invalid affine boundary flux"
    "invalid inner face range")
list(LENGTH cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET cases "${i}" case)
    list(GET messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "transport.scalar.diffusion.reject_${case}"
        TARGET krona_test_diffusion_core
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 45
        LABELS "transport;diffusion;contract"
        SERIAL)
endforeach()

# Standalone tests for the promoted public face-flux and stencil geometry helpers.
add_executable(krona_test_diffusion_face_flux test_face_flux.cpp ../../mesh_fixture.hpp)
target_link_libraries(krona_test_diffusion_face_flux PRIVATE krona_test_harness krona::transport_scalar_diffusion)
foreach(case IN ITEMS geometry_helpers interior_flux_linear boundary_flux_relations)
    krona_add_test(
        NAME "transport.scalar.diffusion.face_flux.${case}"
        TARGET krona_test_diffusion_face_flux
        CASE "${case}"
        LABELS "transport;diffusion"
        TIMEOUT 60
        SERIAL)
endforeach()
set(flux_cases bad_diffusion bad_weight bad_correction bad_boundary bad_boundary_slope)
set(flux_messages "coefficient must be finite and positive" "coefficient must be finite and positive"
    "invalid correction data" "invalid affine boundary flux" "correction-dependent boundary slope")
list(LENGTH flux_cases flux_count)
math(EXPR flux_last "${flux_count}-1")
foreach(i RANGE "${flux_last}")
    list(GET flux_cases "${i}" case)
    list(GET flux_messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "transport.scalar.diffusion.face_flux.reject_${case}"
        TARGET krona_test_diffusion_face_flux
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 45
        LABELS "transport;diffusion;contract"
        SERIAL)
endforeach()
