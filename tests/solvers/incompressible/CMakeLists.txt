if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Incompressible solver tests require an MPI launcher")
endif()

add_executable(krona_test_simple_solver test_simple_solver.cpp)
target_link_libraries(krona_test_simple_solver PRIVATE
    krona_test_harness
    krona::solver_incompressible)

foreach(case IN ITEMS
    poiseuille_steady
    poiseuille_transient
    lid_driven_cavity
    taylor_green_temporal
    nonorthogonal_poiseuille
    variable_viscosity_and_thermal
    mixed_fp32_smoke
    quadratic_without_limiter_cell_sized_velocity
    compatibility_fp32_storage
    hydrostatic_body_force)
    krona_add_test(
        NAME "solvers.incompressible.${case}"
        TARGET krona_test_simple_solver
        CASE "${case}"
        LABELS "solvers;incompressible"
        TIMEOUT 180
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

foreach(ranks IN ITEMS 2 3 4)
    krona_add_test(
        NAME "solvers.incompressible.mpi${ranks}"
        TARGET krona_test_simple_solver
        CASE distributed
        RANKS "${ranks}"
        LABELS "solvers;incompressible;mpi"
        TIMEOUT 180
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()

set(reject_cases
    reject_bad_density
    reject_bad_velocity_relaxation
    reject_bad_pressure_relaxation
    reject_duplicate_tags
    reject_negative_nonorth_correctors
    reject_incompatible_neumann
    reject_small_imbalance_fp32_storage
    reject_steady_on_transient
    reject_advance_without_history
    reject_thermal_tag_collision)
set(reject_messages
    "density must be finite and positive"
    "velocity_relaxation must be finite"
    "pressure_relaxation must be finite"
    "MPI halo tags must be pairwise distinct"
    "nonorthogonal_correctors must be nonnegative"
    "incompatible pure-Neumann pressure-correction RHS"
    "incompatible pure-Neumann pressure-correction RHS"
    "solve_steady requires the steady time scheme"
    "initialize transient history before advancing"
    "MPI tags must not collide with flow solver tags")
list(LENGTH reject_cases count)
math(EXPR last "${count}-1")
foreach(i RANGE "${last}")
    list(GET reject_cases "${i}" case)
    list(GET reject_messages "${i}" expected)
    krona_add_expect_failure_test(
        NAME "solvers.incompressible.${case}"
        TARGET krona_test_simple_solver
        CASE "${case}"
        EXPECT "${expected}"
        TIMEOUT 60
        LABELS "solvers;incompressible;contract"
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
