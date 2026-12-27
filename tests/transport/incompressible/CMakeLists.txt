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

foreach(case IN ITEMS component_sources pressure_source transpose_viscous transpose_viscous_slip_symmetry relaxation shared_matrix_equivalence mixed_conversions)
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

add_executable(krona_test_incompressible_pressure_coupling test_pressure_coupling.cpp)
target_link_libraries(krona_test_incompressible_pressure_coupling PRIVATE
    krona_test_harness
    krona::transport_incompressible
    krona::halo
    krona::time_derivative
    krona::mesh_device)

foreach(case IN ITEMS
    rhie_chow_linear_pressure
    rhie_chow_coefficients
    face_density
    flux_residual
    rhie_chow_checkerboard_damping
    rhie_chow_relaxation_transient_and_backflow
    continuity_source
    discrete_continuity_nonorthogonal
    pressure_pin_and_compatibility
    pressure_coupling_mixed_conversions)
    krona_add_test(
        NAME "transport.incompressible.${case}"
        TARGET krona_test_incompressible_pressure_coupling
        CASE "${case}"
        LABELS "transport;incompressible"
        TIMEOUT 120
        SERIAL)
endforeach()

foreach(ranks IN ITEMS 2 3 4)
    krona_add_test(
        NAME "transport.incompressible.pressure_coupling_mpi${ranks}"
        TARGET krona_test_incompressible_pressure_coupling
        CASE distributed
        RANKS "${ranks}"
        LABELS "transport;incompressible;mpi"
        TIMEOUT 120
        SERIAL)
endforeach()

set(pressure_reject_cases
    reject_short_pressure_diffusivity
    reject_rhie_chow_bad_density
    reject_rhie_chow_bad_d_p
    reject_rhie_chow_bad_alpha
    reject_rhie_chow_backflow_reject
    reject_rhie_chow_outlet_reversed_flux
    reject_rhie_chow_outlet_reversed_flux_shifted
    reject_rhie_chow_unsupported_boundary
    reject_continuity_bad_flux
    reject_continuity_missing_cell_faces
    reject_continuity_incompatible_neumann
    reject_continuity_bad_alpha_p
    reject_continuity_bad_d_p
    reject_pin_nonpositive_diag
    reject_pin_mismatched_entries
    reject_pin_duplicate_gid)
set(pressure_reject_messages
    "invalid component extent or storage"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "alpha_u must be finite"
    "reverse flow at pressure outlet rejected or invalid"
    "reverse flow at pressure outlet rejected or invalid"
    "reverse flow at pressure outlet rejected or invalid"
    "unsupported or invalid boundary condition"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "attach CellFaces adjacency for the compute mesh"
    "incompatible pure-Neumann pressure-correction RHS"
    "alpha_p must be finite"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "nonfinite or unrepresentable matrix/RHS contribution"
    "incompatible system slice/entry map"
    "duplicate global cell ID")
list(LENGTH pressure_reject_cases pressure_count)
math(EXPR pressure_last "${pressure_count}-1")
foreach(i RANGE "${pressure_last}")
    list(GET pressure_reject_cases "${i}" case)
    list(GET pressure_reject_messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "transport.incompressible.${case}"
        TARGET krona_test_incompressible_pressure_coupling
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 45
        LABELS "transport;incompressible;contract"
        SERIAL)
endforeach()
