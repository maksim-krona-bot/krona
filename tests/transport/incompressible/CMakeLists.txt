add_executable(krona_test_incompressible_boundaries test_boundary_adapters.cpp)
target_link_libraries(krona_test_incompressible_boundaries PRIVATE
    krona_test_harness
    krona::transport_incompressible
    krona::mesh_device)
if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Incompressible boundary adapter tests require an MPI launcher")
endif()

foreach(case IN ITEMS pressure_projection momentum_boundary convection_inflow convection_inflow_quadrature float_storage)
    krona_add_test(
        NAME "transport.incompressible.${case}"
        TARGET krona_test_incompressible_boundaries
        CASE "${case}"
        LABELS "transport;incompressible"
        TIMEOUT 120
        SERIAL)
endforeach()

foreach(ranks IN ITEMS 2 3)
    krona_add_test(
        NAME "transport.incompressible.mpi${ranks}"
        TARGET krona_test_incompressible_boundaries
        CASE distributed
        RANKS "${ranks}"
        LABELS "transport;incompressible;mpi"
        TIMEOUT 120
        SERIAL)
endforeach()

set(reject_cases
    reject_pressure_unsupported
    reject_momentum_bad_viscosity
    reject_momentum_bad_correction
    reject_momentum_bad_backflow_reject
    reject_momentum_bad_backflow_dir
    reject_momentum_unsupported
    reject_inflow_backflow_reject
    reject_inflow_symmetry
    reject_temp_inflow_adiabatic
    reject_bad_component)
set(reject_messages
    "unsupported condition for pressure projection"
    "viscosity must be finite and nonnegative"
    "invalid velocity correction"
    "reverse flow at pressure outlet rejected or invalid"
    "reverse flow at pressure outlet rejected or invalid"
    "unsupported or invalid boundary condition"
    "missing or nonfinite inflow value"
    "missing or nonfinite inflow value"
    "missing or nonfinite inflow value"
    "velocity component index must be 0, 1, or 2")
list(LENGTH reject_cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET reject_cases "${i}" case)
    list(GET reject_messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "transport.incompressible.${case}"
        TARGET krona_test_incompressible_boundaries
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 45
        LABELS "transport;incompressible;contract"
        SERIAL)
endforeach()

add_executable(krona_test_incompressible_momentum test_momentum_helpers.cpp)
target_link_libraries(krona_test_incompressible_momentum PRIVATE
    krona_test_harness
    krona::transport_incompressible
    krona::transport_transient
    krona::mesh_device)

foreach(case IN ITEMS pressure_source transpose_viscous transpose_viscous_slip_symmetry relaxation shared_matrix_equivalence mixed_conversions)
    krona_add_test(
        NAME "transport.incompressible.${case}"
        TARGET krona_test_incompressible_momentum
        CASE "${case}"
        LABELS "transport;incompressible"
        TIMEOUT 120
        SERIAL)
endforeach()

foreach(ranks IN ITEMS 2 3 4)
    krona_add_test(
        NAME "transport.incompressible.momentum_mpi${ranks}"
        TARGET krona_test_incompressible_momentum
        CASE distributed
        RANKS "${ranks}"
        LABELS "transport;incompressible;mpi"
        TIMEOUT 120
        SERIAL)
endforeach()

set(momentum_reject_cases
    reject_pressure_source_bad_component
    reject_pressure_source_nan_gradient
    reject_pressure_source_short_gradient
    reject_pressure_source_mismatched_rhs
    reject_transpose_bad_viscosity
    reject_transpose_bad_bulk_viscosity
    reject_transpose_nan_gradient
    reject_transpose_bad_normal
    reject_transpose_ungrouped_faces
    reject_transpose_missing_cell_faces
    reject_transpose_unsupported_boundary
    reject_relaxation_alpha_zero
    reject_relaxation_alpha_gt_one
    reject_relaxation_alpha_nan
    reject_relaxation_nonpositive_diag
    reject_relaxation_negative_bc_diag
    reject_relaxation_fp32_overflow)
set(momentum_reject_messages
    "component index must be 0, 1, or 2"
    "source density must be finite"
    "gradient extent is too short"
    "RHS component extents must match"
    "viscosity must be finite and nonnegative"
    "viscosity must be finite and nonnegative"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "faces must be grouped"
    "attach CellFaces adjacency for the compute mesh"
    "unsupported or invalid boundary condition"
    "alpha_u must be finite"
    "alpha_u must be finite"
    "alpha_u must be finite"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "nonfinite or unrepresentable matrix/RHS contribution")
list(LENGTH momentum_reject_cases momentum_count)
math(EXPR momentum_last "${momentum_count}-1")
foreach(i RANGE "${momentum_last}")
    list(GET momentum_reject_cases "${i}" case)
    list(GET momentum_reject_messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "transport.incompressible.${case}"
        TARGET krona_test_incompressible_momentum
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 45
        LABELS "transport;incompressible;contract"
        SERIAL)
endforeach()
