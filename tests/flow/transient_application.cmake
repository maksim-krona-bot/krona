function(run_mpi program)
    execute_process(
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
            ${MPIEXEC_PREFLAGS} "${program}" ${MPIEXEC_POSTFLAGS} ${ARGN}
        WORKING_DIRECTORY "${TEST_DIR}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${program} ${ARGN} failed (${result})\n${output}\n${error}")
    endif()
    set(run_log "${output}\n${error}" PARENT_SCOPE)
endfunction()

function(expect_log pattern)
    if(NOT run_log MATCHES "${pattern}")
        message(FATAL_ERROR "Missing log pattern: ${pattern}\n${run_log}")
    endif()
endfunction()

file(REMOVE_RECURSE "${TEST_DIR}")
file(MAKE_DIRECTORY "${TEST_DIR}")
file(WRITE "${TEST_DIR}/bc.toml" [=[
[[boundary_condition]]
patch_id = 0
name = "inlet"
type = "SUPERSONIC_INLET"
pressure = 100000.0
temperature = 240.0
velocity = [650.0, 0.0, 0.0]

[[boundary_condition]]
patch_id = 1
name = "walls"
type = "SYMMETRY"

[[boundary_condition]]
patch_id = 2
name = "outlet"
type = "SUPERSONIC_OUTLET"
]=])

set(initial [=[
[flow.initial]
pressure = 100000.0
temperature = 300.0
velocity = [650.0, 0.0, 0.0]
]=])
if(PRECISION_PROFILE STREQUAL "FP32")
    set(pseudo_rel_tol 1e-5)
    set(linear_rel_tol 1e-5)
else()
    set(pseudo_rel_tol 1e-10)
    set(linear_rel_tol 1e-8)
endif()
set(iterations "[flow.pseudo_time]
cfl = 1000.0
iterations = 60
absolute_tolerance = 1e-5
relative_tolerance = ${pseudo_rel_tol}

[flow.linear_solver]
relative_tolerance = ${linear_rel_tol}
")
file(WRITE "${TEST_DIR}/steady.toml"
    "${initial}\n[flow.pseudo_time]\nmaximum_iterations = 1\n")
file(WRITE "${TEST_DIR}/transient.toml"
    "${initial}\n${iterations}\n[flow.time]\nscheme = \"bdf2\"\ndt = 0.001\nsteps = 3\n[flow.output]\nevery = 2\n")
file(WRITE "${TEST_DIR}/restart.toml"
    "[flow.initial]\nsnapshot = \"transient/step_3.h5\"\n[flow.pseudo_time]\nmaximum_iterations = 1\n"
    "[flow.time]\nscheme = \"bdf2\"\ndt = 0.002\nsteps = 2\n[flow.output]\nevery = 1\n")
file(WRITE "${TEST_DIR}/backward_euler.toml"
    "${initial}\n${iterations}\n[flow.time]\nscheme = \"backward_euler\"\ndt = 0.001\nsteps = 2\n[flow.output]\nevery = 0\n")

run_mpi("${FIXTURE}" mesh mesh.h5)
run_mpi("${APP}" mesh.h5 steady.toml bc.toml --outdir=steady)
run_mpi("${FIXTURE}" inspect mesh.h5 steady/euler.h5 1 0 0)
run_mpi("${APP}" mesh.h5 transient.toml bc.toml --outdir=transient -v)
expect_log("accepted step=1[^\n]*scheme=backward_euler")
expect_log("accepted step=2[^\n]*scheme=bdf2")
if(EXISTS "${TEST_DIR}/transient/step_1.h5")
    message(FATAL_ERROR "every=2 wrote a snapshot at physical step 1")
endif()
# On the inlet cell, the HLLC contact wave satisfies rho' = 650 * (rho_in - rho).
# Check BE startup followed by the BDF2 recurrence, with unit cell volume and area.
run_mpi("${FIXTURE}" inspect mesh.h5 transient/step_2.h5 2 0.002 0.001 1.355391288269)
run_mpi("${FIXTURE}" inspect mesh.h5 transient/step_3.h5 3 0.003 0.001 1.403017323532)

run_mpi("${APP}" mesh.h5 backward_euler.toml bc.toml --outdir=backward_euler -v)
expect_log("accepted step=2[^\n]*scheme=backward_euler")
run_mpi("${FIXTURE}" inspect mesh.h5 backward_euler/euler.h5 2 0.002 0.001 1.344913935372)

run_mpi("${APP}" mesh.h5 restart.toml bc.toml --outdir=restart -v)
expect_log("accepted step=4[^\n]*scheme=backward_euler[^\n]*iteration limit reached")
expect_log("accepted step=5[^\n]*scheme=bdf2")
run_mpi("${FIXTURE}" inspect mesh.h5 restart/step_4.h5 4 0.005 0.002)
run_mpi("${FIXTURE}" inspect mesh.h5 restart/step_5.h5 5 0.007 0.002)
