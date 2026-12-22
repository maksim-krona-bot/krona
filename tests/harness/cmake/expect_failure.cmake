# Unified negative-test launcher for expected fatal contract violations.
#
# Required variables:
#   PROGRAM               Path to the test executable.
#   CASE                  Test-case name passed to the executable.
#   EXPECT                Diagnostic substring (or regex when REGEX=ON) required in output.
#   MPIEXEC_EXECUTABLE    MPI launcher path.
#   MPIEXEC_NUMPROC_FLAG  Flag preceding the rank count.
#
# Optional variables:
#   RANKS                 Number of MPI ranks (default: 1).
#   TIMEOUT               Timeout in seconds (default: 60).
#   REGEX                 Interpret EXPECT as a CMake regular expression (default: OFF).
#   REQUIRE_FATAL_PREFIX  Extra literal prefix that must appear (e.g. "[KRONA fatal]").
#   SKIP_MARKER           When non-empty and present with exit code 0, treat the test as skipped.
#   REMOVE_FILES          Semicolon-separated list of temporary files to delete after the run.
#   VERBOSE               Print child stdout/stderr even on pass (default: ON).
#   MPIEXEC_PREFLAGS      Extra flags passed before PROGRAM.
#   MPIEXEC_POSTFLAGS     Extra flags passed after PROGRAM.

foreach(required IN ITEMS PROGRAM CASE EXPECT MPIEXEC_EXECUTABLE MPIEXEC_NUMPROC_FLAG)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "expect_failure.cmake: ${required} is required")
    endif()
endforeach()

if(NOT DEFINED RANKS)
    set(RANKS 1)
endif()
if(NOT DEFINED TIMEOUT)
    set(TIMEOUT 60)
endif()
if(NOT DEFINED REGEX)
    set(REGEX OFF)
endif()
if(NOT DEFINED VERBOSE)
    set(VERBOSE ON)
endif()

execute_process(
    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${RANKS}"
        ${MPIEXEC_PREFLAGS} "${PROGRAM}" ${MPIEXEC_POSTFLAGS} "${CASE}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
    TIMEOUT "${TIMEOUT}")

if(DEFINED REMOVE_FILES AND NOT "${REMOVE_FILES}" STREQUAL "")
    file(REMOVE ${REMOVE_FILES})
endif()

set(log "${output}\n${error}")
if(VERBOSE)
    message("${output}${error}")
endif()

if("${result}" MATCHES "[Tt]imeout")
    message(FATAL_ERROR "${CASE} did not terminate within ${TIMEOUT} seconds: ${result}\n${log}")
endif()
if(NOT "${result}" MATCHES "^-?[0-9]+$")
    message(FATAL_ERROR "${CASE} did not terminate with an exit code: ${result}\n${log}")
endif()

# Allow optional assertion-gated cases to exit cleanly when explicitly marked unavailable.
if(DEFINED SKIP_MARKER AND NOT "${SKIP_MARKER}" STREQUAL "" AND "${result}" STREQUAL "0")
    string(FIND "${log}" "${SKIP_MARKER}" skipped)
    if(NOT skipped EQUAL -1)
        message("${SKIP_MARKER}: test case '${CASE}' is unavailable in this build")
        return()
    endif()
endif()

if("${result}" STREQUAL "0")
    message(FATAL_ERROR "${CASE} unexpectedly succeeded\n${log}")
endif()

if(DEFINED REQUIRE_FATAL_PREFIX AND NOT "${REQUIRE_FATAL_PREFIX}" STREQUAL "")
    string(FIND "${log}" "${REQUIRE_FATAL_PREFIX}" fatal_pos)
    if(fatal_pos EQUAL -1)
        message(FATAL_ERROR "${CASE} did not emit required prefix '${REQUIRE_FATAL_PREFIX}'\n${log}")
    endif()
endif()

if(REGEX)
    if(NOT "${log}" MATCHES "${EXPECT}")
        message(FATAL_ERROR "${CASE} failed for the wrong reason (exit=${result}); expected regex '${EXPECT}'\n${log}")
    endif()
else()
    string(FIND "${log}" "${EXPECT}" match_pos)
    if(match_pos EQUAL -1)
        message(FATAL_ERROR "${CASE} failed for the wrong reason (exit=${result}); expected '${EXPECT}'\n${log}")
    endif()
endif()
