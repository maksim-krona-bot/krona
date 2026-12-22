# Shared CTest registration helpers for KRONA test suites.

set(KRONA_TEST_EXPECT_FAILURE_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/expect_failure.cmake"
    CACHE INTERNAL "Path to KRONA's unified negative-test launcher script")

# Registers a standard positive test case (MPI by default, or standalone with NO_MPI).
#
# Usage:
#   krona_add_test(
#       NAME <ctest-name>
#       TARGET <cmake-target>
#       [CASE <cli-case-name>]
#       [RANKS <n>]              # default: 1
#       [TIMEOUT <seconds>]      # default: 120
#       [LABELS <l1;l2;...>]
#       [ENV <k=v;...>]
#       [ARGS <arg1;arg2;...>]
#       [SERIAL]
#       [NO_MPI])
function(krona_add_test)
    cmake_parse_arguments(ARG "SERIAL;NO_MPI" "NAME;TARGET;CASE;RANKS;TIMEOUT" "LABELS;ENV;ARGS" ${ARGN})
    if(NOT ARG_NAME OR NOT ARG_TARGET)
        message(FATAL_ERROR "krona_add_test: NAME and TARGET are required")
    endif()
    if(NOT DEFINED ARG_RANKS)
        set(ARG_RANKS 1)
    endif()
    if(NOT DEFINED ARG_TIMEOUT)
        set(ARG_TIMEOUT 120)
    endif()

    set(extra_args)
    if(DEFINED ARG_CASE AND NOT "${ARG_CASE}" STREQUAL "")
        list(APPEND extra_args "${ARG_CASE}")
    endif()
    if(ARG_ARGS)
        list(APPEND extra_args ${ARG_ARGS})
    endif()

    if(ARG_NO_MPI)
        add_test(NAME "${ARG_NAME}" COMMAND "$<TARGET_FILE:${ARG_TARGET}>" ${extra_args})
    else()
        if(NOT MPIEXEC_EXECUTABLE)
            message(FATAL_ERROR "krona_add_test: '${ARG_NAME}' requires an MPI launcher")
        endif()
        add_test(NAME "${ARG_NAME}"
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${ARG_RANKS}"
                ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:${ARG_TARGET}>" ${MPIEXEC_POSTFLAGS} ${extra_args})
    endif()

    set_tests_properties("${ARG_NAME}" PROPERTIES TIMEOUT "${ARG_TIMEOUT}")
    if(ARG_LABELS)
        set_tests_properties("${ARG_NAME}" PROPERTIES LABELS "${ARG_LABELS}")
    endif()
    if(ARG_RANKS GREATER 1)
        set_tests_properties("${ARG_NAME}" PROPERTIES PROCESSORS "${ARG_RANKS}" RUN_SERIAL TRUE)
    elseif(ARG_SERIAL)
        set_tests_properties("${ARG_NAME}" PROPERTIES RUN_SERIAL TRUE)
    endif()
    if(ARG_ENV)
        set_tests_properties("${ARG_NAME}" PROPERTIES ENVIRONMENT "${ARG_ENV}")
    endif()
endfunction()

# Registers a contract-rejection test backed by tests/harness/cmake/expect_failure.cmake.
#
# Usage:
#   krona_add_expect_failure_test(
#       NAME <ctest-name>
#       TARGET <cmake-target>
#       CASE <cli-case-name>
#       EXPECT <substring-or-regex>
#       [RANKS <n>]                      # default: 1
#       [TIMEOUT <seconds>]              # default: 60
#       [REQUIRE_FATAL_PREFIX <prefix>]
#       [SKIP_MARKER <marker>]
#       [REMOVE_FILES <file1;file2;...>]
#       [LABELS <l1;l2;...>]
#       [ENV <k=v;...>]
#       [REGEX]
#       [QUIET]
#       [SERIAL])
function(krona_add_expect_failure_test)
    cmake_parse_arguments(ARG "REGEX;QUIET;SERIAL"
        "NAME;TARGET;CASE;EXPECT;RANKS;TIMEOUT;REQUIRE_FATAL_PREFIX;SKIP_MARKER"
        "LABELS;ENV;REMOVE_FILES" ${ARGN})
    foreach(required IN ITEMS NAME TARGET CASE EXPECT)
        if(NOT DEFINED ARG_${required} OR "${ARG_${required}}" STREQUAL "")
            message(FATAL_ERROR "krona_add_expect_failure_test: ${required} is required")
        endif()
    endforeach()
    if(NOT MPIEXEC_EXECUTABLE)
        message(FATAL_ERROR "krona_add_expect_failure_test: '${ARG_NAME}' requires an MPI launcher")
    endif()
    if(NOT DEFINED ARG_RANKS)
        set(ARG_RANKS 1)
    endif()
    if(NOT DEFINED ARG_TIMEOUT)
        set(ARG_TIMEOUT 60)
    endif()

    set(script_args
        "-DPROGRAM=$<TARGET_FILE:${ARG_TARGET}>"
        "-DCASE=${ARG_CASE}"
        "-DEXPECT=${ARG_EXPECT}"
        "-DRANKS=${ARG_RANKS}"
        "-DTIMEOUT=${ARG_TIMEOUT}"
        "-DMPIEXEC_EXECUTABLE=${MPIEXEC_EXECUTABLE}"
        "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
        "-DMPIEXEC_PREFLAGS=${MPIEXEC_PREFLAGS}"
        "-DMPIEXEC_POSTFLAGS=${MPIEXEC_POSTFLAGS}")
    if(ARG_REGEX)
        list(APPEND script_args "-DREGEX=ON")
    endif()
    if(ARG_QUIET)
        list(APPEND script_args "-DVERBOSE=OFF")
    endif()
    if(DEFINED ARG_REQUIRE_FATAL_PREFIX AND NOT "${ARG_REQUIRE_FATAL_PREFIX}" STREQUAL "")
        list(APPEND script_args "-DREQUIRE_FATAL_PREFIX=${ARG_REQUIRE_FATAL_PREFIX}")
    endif()
    if(DEFINED ARG_SKIP_MARKER AND NOT "${ARG_SKIP_MARKER}" STREQUAL "")
        list(APPEND script_args "-DSKIP_MARKER=${ARG_SKIP_MARKER}")
    endif()
    if(ARG_REMOVE_FILES)
        # Escape semicolons so CMake does not split the list into separate CLI arguments.
        string(REPLACE ";" "\\;" remove_files_arg "${ARG_REMOVE_FILES}")
        list(APPEND script_args "-DREMOVE_FILES=${remove_files_arg}")
    endif()

    add_test(NAME "${ARG_NAME}"
        COMMAND "${CMAKE_COMMAND}" ${script_args} -P "${KRONA_TEST_EXPECT_FAILURE_SCRIPT}")

    # Give CTest a small buffer over the script timeout so the script can report timeouts cleanly.
    math(EXPR ctest_timeout "${ARG_TIMEOUT} + 15")
    set_tests_properties("${ARG_NAME}" PROPERTIES TIMEOUT "${ctest_timeout}")
    if(ARG_LABELS)
        set_tests_properties("${ARG_NAME}" PROPERTIES LABELS "${ARG_LABELS}")
    endif()
    if(ARG_RANKS GREATER 1)
        set_tests_properties("${ARG_NAME}" PROPERTIES PROCESSORS "${ARG_RANKS}" RUN_SERIAL TRUE)
    elseif(ARG_SERIAL)
        set_tests_properties("${ARG_NAME}" PROPERTIES RUN_SERIAL TRUE)
    endif()
    if(ARG_ENV)
        set_tests_properties("${ARG_NAME}" PROPERTIES ENVIRONMENT "${ARG_ENV}")
    endif()
endfunction()
