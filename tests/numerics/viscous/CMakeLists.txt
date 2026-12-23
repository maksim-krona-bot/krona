# Constitutive laws and flux adapters are checked against analytic reference values.
add_executable(krona_test_viscous test_viscous.cpp)
target_link_libraries(krona_test_viscous PRIVATE
    krona_test_harness krona::viscous krona::riemann krona::transport_properties)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Viscous flux tests require an MPI launcher")
endif()
# CPU checks cover physical contracts; the device case repeats analytic flux checks in kernels.
foreach(case IN ITEMS shear rigid_rotation dilation fourier energy covariance nonthermal properties invalid device)
    krona_add_test(
        NAME "numerics.viscous.${case}"
        TARGET krona_test_viscous
        CASE "${case}"
        LABELS "numerics;viscous"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
