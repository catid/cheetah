# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Modular CMake fragment for OSS-Fuzz-ready libFuzzer targets in Cheetah-RS.
# Included conditionally at the end of the root CMakeLists.txt.
#
# Provides (when CHEETAH_BUILD_FUZZERS=ON):
#   - cheetah_fuzz_lib     : fuzz- and sanitizer-instrumented static library
#                            built from CHEETAH_BASELINE_SOURCES and
#                            CHEETAH_SIMD_LEAF_SOURCES while strictly preserving
#                            Track 0's per-TU baseline x86-64 and SIMD leaf flags
#   - fuzz_cheetah_c_api   : all 38 exported C ABI functions (33 CHEETAH_1.0 + 5 CHEETAH_1.1) under hostile inputs
#   - fuzz_cheetah_codec   : within-engine cross-ISA differential parity fuzzer
#   - fuzz_shard_ec        : ShardEC recovery & BUG-17 zero-partial-write fuzzer
#   - fuzz_smoke           : custom target running deterministic smoke iterations
#   - CTest *_smoke tests  : deterministic smoke tests when CHEETAH_BUILD_TESTS=ON

include(CheckCXXSourceCompiles)

option(CHEETAH_BUILD_FUZZERS
    "Build libFuzzer targets (requires Clang)" OFF)
set(CHEETAH_FUZZER_SANITIZERS "address,undefined" CACHE STRING
    "Comma-separated sanitizers for default local libFuzzer builds (e.g. 'address,undefined', 'undefined', 'thread', or '' for coverage-only; ignored for compile flags when CHEETAH_FUZZ_COMPILE_FLAGS is set and ignored entirely when CHEETAH_FUZZ_LINK_FLAGS or ENV{LIB_FUZZING_ENGINE} is set)")
set(CHEETAH_FUZZ_COMPILE_FLAGS "" CACHE STRING
    "Optional explicit compiler flags for fuzz-instrumented targets (overrides default -fsanitize=fuzzer-no-link,<sanitizers> -fno-sanitize-recover=all -fno-omit-frame-pointer -gline-tables-only -O2; default link flags still honor CHEETAH_FUZZER_SANITIZERS unless CHEETAH_FUZZ_LINK_FLAGS or ENV{LIB_FUZZING_ENGINE} is set)")
set(CHEETAH_FUZZ_LINK_FLAGS "" CACHE STRING
    "Optional explicit fuzzing engine link flags or archive path (takes precedence over ENV{LIB_FUZZING_ENGINE} and CHEETAH_FUZZER_SANITIZERS; defaults to ENV{LIB_FUZZING_ENGINE} if set, else -fsanitize=fuzzer,<sanitizers> -fno-sanitize-recover=all)")
set(CHEETAH_FUZZ_SMOKE_RUNS "200" CACHE STRING
    "Number of deterministic libFuzzer iterations per target for CTest *_smoke tests and fuzz_smoke")

if(NOT CHEETAH_BUILD_FUZZERS)
    return()
endif()

# ----------------------------------------------------------------------------
# Compiler & Configuration Validation
# ----------------------------------------------------------------------------
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
        "CHEETAH_BUILD_FUZZERS=ON requires a Clang C++ compiler with libFuzzer support "
        "(detected compiler: '${CMAKE_CXX_COMPILER_ID}'). "
        "Re-configure with e.g. -DCMAKE_CXX_COMPILER=clang++-20.")
endif()

if(MSVC)
    message(FATAL_ERROR
        "CHEETAH_BUILD_FUZZERS=ON requires a POSIX/GNU-style Clang driver "
        "(MSVC/clang-cl is not supported for libFuzzer targets).")
endif()

if(NOT TARGET cheetah)
    message(FATAL_ERROR
        "cmake/fuzz.cmake must be included after the cheetah library target is defined.")
endif()

if(NOT CHEETAH_BASELINE_SOURCES)
    message(FATAL_ERROR
        "CHEETAH_BASELINE_SOURCES is empty; cannot construct cheetah_fuzz_lib.")
endif()

find_package(Threads REQUIRED)

if(NOT CHEETAH_FUZZ_SMOKE_RUNS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR
        "CHEETAH_FUZZ_SMOKE_RUNS must be a positive integer (got '${CHEETAH_FUZZ_SMOKE_RUNS}').")
endif()

get_filename_component(_cheetah_fuzz_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# ----------------------------------------------------------------------------
# Fuzzing Engine & Sanitizer Flag Resolution (Local Clang + OSS-Fuzz)
# ----------------------------------------------------------------------------
set(_cheetah_fuzz_san_csv "")
if(NOT "${CHEETAH_FUZZER_SANITIZERS}" STREQUAL "")
    if(NOT CHEETAH_FUZZER_SANITIZERS MATCHES "^[A-Za-z0-9_,-]+$")
        message(FATAL_ERROR
            "CHEETAH_FUZZER_SANITIZERS must be a comma-separated list of Clang sanitizer names "
            "(got '${CHEETAH_FUZZER_SANITIZERS}').")
    endif()
    string(REPLACE "," ";" _cheetah_san_parts "${CHEETAH_FUZZER_SANITIZERS}")
    set(_cheetah_san_clean "")
    foreach(_sp IN LISTS _cheetah_san_parts)
        if("${_sp}" STREQUAL "" OR "${_sp}" STREQUAL "fuzzer" OR "${_sp}" STREQUAL "fuzzer-no-link")
            continue()
        endif()
        list(APPEND _cheetah_san_clean "${_sp}")
    endforeach()
    list(REMOVE_DUPLICATES _cheetah_san_clean)
    string(JOIN "," _cheetah_fuzz_san_csv ${_cheetah_san_clean})
endif()

set(_cheetah_fuzz_env_engine "$ENV{LIB_FUZZING_ENGINE}")
set(_cheetah_fuzz_custom_engine FALSE)
set(_cheetah_fuzz_is_libfuzzer_driver TRUE)

if(NOT "${CHEETAH_FUZZ_LINK_FLAGS}" STREQUAL "")
    separate_arguments(_cheetah_fuzz_link_items UNIX_COMMAND "${CHEETAH_FUZZ_LINK_FLAGS}")
    set(_cheetah_fuzz_custom_engine TRUE)
    set(_cheetah_fuzz_is_libfuzzer_driver FALSE)
    foreach(_lt IN LISTS _cheetah_fuzz_link_items)
        if(_lt MATCHES "^-fsanitize=([^ ,]+,)*fuzzer(,|$)")
            set(_cheetah_fuzz_is_libfuzzer_driver TRUE)
        endif()
    endforeach()
elseif(NOT "${_cheetah_fuzz_env_engine}" STREQUAL "")
    separate_arguments(_cheetah_fuzz_link_items UNIX_COMMAND "${_cheetah_fuzz_env_engine}")
    set(_cheetah_fuzz_custom_engine TRUE)
    set(_cheetah_fuzz_is_libfuzzer_driver FALSE)
    foreach(_lt IN LISTS _cheetah_fuzz_link_items)
        if(_lt MATCHES "^-fsanitize=([^ ,]+,)*fuzzer(,|$)")
            set(_cheetah_fuzz_is_libfuzzer_driver TRUE)
        endif()
    endforeach()
else()
    if(NOT "${_cheetah_fuzz_san_csv}" STREQUAL "")
        set(_cheetah_fuzz_link_items
            "-fsanitize=fuzzer,${_cheetah_fuzz_san_csv}"
            -fno-sanitize-recover=all
        )
    else()
        set(_cheetah_fuzz_link_items
            -fsanitize=fuzzer
        )
    endif()
endif()

function(_cheetah_fuzz_resolve_cfg_compile_flags inherited_cxx out_var)
    set(_flags "")
    if(NOT "${CHEETAH_FUZZ_COMPILE_FLAGS}" STREQUAL "")
        separate_arguments(_flags UNIX_COMMAND "${CHEETAH_FUZZ_COMPILE_FLAGS}")
    elseif(NOT _cheetah_fuzz_custom_engine)
        if(NOT "${_cheetah_fuzz_san_csv}" STREQUAL "")
            set(_flags
                "-fsanitize=fuzzer-no-link,${_cheetah_fuzz_san_csv}"
                -fno-sanitize-recover=all
                -fno-omit-frame-pointer
                -gline-tables-only
                -O2
            )
        else()
            set(_flags
                -fsanitize=fuzzer-no-link
                -fno-omit-frame-pointer
                -gline-tables-only
                -O2
            )
        endif()
    else()
        # Custom link engine (e.g. OSS-Fuzz $LIB_FUZZING_ENGINE or CHEETAH_FUZZ_LINK_FLAGS):
        # Tokenize inherited CXXFLAGS safely so path substrings never suppress coverage,
        # while honoring pre-configured OSS-Fuzz sanitizer/coverage flags without conflict.
        set(_inh_clean "${inherited_cxx}")
        string(REPLACE "[" "_CF_LBR_" _inh_clean "${_inh_clean}")
        string(REPLACE "]" "_CF_RBR_" _inh_clean "${_inh_clean}")
        string(REPLACE ";" "_CF_SEMI_" _inh_clean "${_inh_clean}")
        separate_arguments(_inh_toks UNIX_COMMAND "${_inh_clean}")
        string(REPLACE "\\" "_CF_BSL_" _inh_toks "${_inh_toks}")

        set(_inh_has_san_or_cov FALSE)
        set(_inh_has_cov FALSE)
        foreach(_tok IN LISTS _inh_toks)
            if(_tok MATCHES "^-fsanitize=")
                set(_inh_has_san_or_cov TRUE)
                if(_tok MATCHES "^-fsanitize=([^ ,]+,)*fuzzer(-no-link)?(,|$)")
                    set(_inh_has_cov TRUE)
                endif()
            elseif(_tok MATCHES "^-fsanitize-coverage=" OR
                   _tok MATCHES "^-fprofile-instr-generate(=.*)?$")
                set(_inh_has_san_or_cov TRUE)
                set(_inh_has_cov TRUE)
            endif()
        endforeach()

        if(NOT _inh_has_san_or_cov)
            set(_has_san_fuzzer FALSE)
            foreach(_tok IN LISTS _cheetah_fuzz_link_items)
                if(_tok MATCHES "^-fsanitize=(.+)$")
                    set(_san_list "${CMAKE_MATCH_1}")
                    string(REGEX REPLACE "(^|,)fuzzer(,|$)" "\\1fuzzer-no-link\\2" _san_list "${_san_list}")
                    list(APPEND _flags "-fsanitize=${_san_list}")
                    if(_san_list MATCHES "(^|,)fuzzer-no-link(,|$)")
                        set(_has_san_fuzzer TRUE)
                    endif()
                elseif(_tok MATCHES "^-fno-sanitize-recover")
                    list(APPEND _flags "${_tok}")
                endif()
            endforeach()
            if(NOT _has_san_fuzzer)
                list(APPEND _flags -fsanitize=fuzzer-no-link)
            endif()
            list(APPEND _flags -fno-omit-frame-pointer -gline-tables-only -O2)
        elseif(NOT _inh_has_cov)
            list(APPEND _flags -fsanitize=fuzzer-no-link)
        endif()
    endif()
    set(${out_var} "${_flags}" PARENT_SCOPE)
endfunction()

set(_cheetah_fuzz_compile_items "")
set(_cheetah_fuzz_probe_compile_items "")
set(_cheetah_fuzz_probe_inherited_cxx "${CMAKE_CXX_FLAGS}")

if(CMAKE_CONFIGURATION_TYPES)
    set(_cheetah_fuzz_probe_cfg "")
    if(CMAKE_TRY_COMPILE_CONFIGURATION)
        set(_cheetah_fuzz_probe_cfg "${CMAKE_TRY_COMPILE_CONFIGURATION}")
    endif()
    set(_cheetah_fuzz_first_cfg TRUE)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${_cfg}" _cfg_uc)
        set(_cfg_inherited "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_cfg_uc}}")
        _cheetah_fuzz_resolve_cfg_compile_flags("${_cfg_inherited}" _cfg_flags)
        foreach(_f IN LISTS _cfg_flags)
            list(APPEND _cheetah_fuzz_compile_items "$<$<CONFIG:${_cfg}>:${_f}>")
        endforeach()
        if((_cheetah_fuzz_probe_cfg STREQUAL "" AND _cheetah_fuzz_first_cfg) OR
           ("${_cfg}" STREQUAL "${_cheetah_fuzz_probe_cfg}"))
            set(_cheetah_fuzz_probe_compile_items "${_cfg_flags}")
            set(_cheetah_fuzz_probe_inherited_cxx "${_cfg_inherited}")
            set(_cheetah_fuzz_first_cfg FALSE)
        endif()
    endforeach()
else()
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _cheetah_fuzz_bt_uc)
    if(NOT "${_cheetah_fuzz_bt_uc}" STREQUAL "")
        set(_cheetah_fuzz_probe_inherited_cxx "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_cheetah_fuzz_bt_uc}}")
    endif()
    _cheetah_fuzz_resolve_cfg_compile_flags("${_cheetah_fuzz_probe_inherited_cxx}" _cheetah_fuzz_compile_items)
    set(_cheetah_fuzz_probe_compile_items "${_cheetah_fuzz_compile_items}")
endif()

# Verify that the Clang toolchain and chosen fuzzing engine link cleanly at configure time.
set(_cheetah_fuzz_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
set(_cheetah_fuzz_saved_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
set(_cheetah_fuzz_saved_req_link_opts "${CMAKE_REQUIRED_LINK_OPTIONS}")
set(_cheetah_fuzz_saved_req_quiet "${CMAKE_REQUIRED_QUIET}")

set(_cheetah_fuzz_probe_flags_list "")
foreach(_pf IN LISTS _cheetah_fuzz_probe_compile_items)
    if(_pf MATCHES "[ \t;]")
        string(REPLACE "\"" "\\\"" _pf_esc "${_pf}")
        list(APPEND _cheetah_fuzz_probe_flags_list "\"${_pf_esc}\"")
    else()
        list(APPEND _cheetah_fuzz_probe_flags_list "${_pf}")
    endif()
endforeach()
set(_cheetah_fuzz_probe_flags "")
if(_cheetah_fuzz_probe_flags_list)
    string(JOIN " " _cheetah_fuzz_probe_flags ${_cheetah_fuzz_probe_flags_list})
endif()
set(CMAKE_REQUIRED_FLAGS "${_cheetah_fuzz_probe_flags}")
set(CMAKE_REQUIRED_LINK_OPTIONS "")
set(CMAKE_REQUIRED_LIBRARIES ${_cheetah_fuzz_link_items})
set(CMAKE_REQUIRED_QUIET FALSE)

string(MD5 _cheetah_fuzz_probe_sig
    "${CMAKE_CXX_COMPILER};${_cheetah_fuzz_probe_inherited_cxx};${CMAKE_EXE_LINKER_FLAGS};${_cheetah_fuzz_probe_compile_items};${_cheetah_fuzz_link_items}")
set(_cheetah_fuzz_probe_var "_cheetah_fuzz_engine_works_${_cheetah_fuzz_probe_sig}")

check_cxx_source_compiles("
#include <cstddef>
#include <cstdint>
extern \"C\" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    return (data == nullptr && size > 0u) ? 1 : 0;
}
" ${_cheetah_fuzz_probe_var})

set(CMAKE_REQUIRED_FLAGS "${_cheetah_fuzz_saved_req_flags}")
set(CMAKE_REQUIRED_LIBRARIES "${_cheetah_fuzz_saved_req_libs}")
set(CMAKE_REQUIRED_LINK_OPTIONS "${_cheetah_fuzz_saved_req_link_opts}")
set(CMAKE_REQUIRED_QUIET "${_cheetah_fuzz_saved_req_quiet}")

if(NOT ${_cheetah_fuzz_probe_var})
    message(FATAL_ERROR
        "CHEETAH_BUILD_FUZZERS=ON failed to compile and link a minimal libFuzzer probe "
        "with compiler '${CMAKE_CXX_COMPILER}' and link flags '${_cheetah_fuzz_link_items}'. "
        "Ensure libFuzzer and sanitizer runtimes are installed (e.g. clang++-20 on Ubuntu), "
        "or pass explicit CHEETAH_FUZZ_LINK_FLAGS / LIB_FUZZING_ENGINE.")
endif()

# ----------------------------------------------------------------------------
# Fuzz-Instrumented Static Library (Strict Per-TU ISA Isolation!)
#   - Uses CHEETAH_BASELINE_SOURCES and CHEETAH_SIMD_LEAF_SOURCES directly in
#     the root directory scope so every baseline TU retains Track 0's exact
#     CHEETAH_X86_BASELINE_FLAGS (-march=x86-64 -mno-*) and every SIMD leaf TU
#     retains its exact per-file SIMD COMPILE_OPTIONS & COMPILE_DEFINITIONS.
#   - Target-level COMPILE_OPTIONS carry ZERO -march/-mtune/-m* ISA flags.
#   - UNITY_BUILD and IPO/LTO are unconditionally disabled across all configs
#     so cross-TU inlining can never leak VEX/EVEX into baseline objects.
# ----------------------------------------------------------------------------
add_library(cheetah_fuzz_lib STATIC
    ${CHEETAH_BASELINE_SOURCES}
    ${CHEETAH_SIMD_LEAF_SOURCES}
)
# Keep cheetah_fuzz_lib strictly on the production Diag-OFF path (never forward
# CHEETAH_ENABLE_POOL_DIAG=1 even when enabled for diagnostic test builds).
target_compile_definitions(cheetah_fuzz_lib PRIVATE ${CHEETAH_ISA_DEFINES})
target_compile_features(cheetah_fuzz_lib PRIVATE cxx_std_20)
set_target_properties(cheetah_fuzz_lib PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    UNITY_BUILD OFF
)
if(COMMAND _cheetah_disable_ipo_all_configs)
    _cheetah_disable_ipo_all_configs(cheetah_fuzz_lib)
else()
    set_target_properties(cheetah_fuzz_lib PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
endif()
target_include_directories(cheetah_fuzz_lib
    PUBLIC
        "${_cheetah_fuzz_root}/include"
    PRIVATE
        "${_cheetah_fuzz_root}/src/internal"
)
target_compile_options(cheetah_fuzz_lib PRIVATE
    ${CHEETAH_WARN_FLAGS}
    ${_cheetah_fuzz_compile_items}
)
target_link_libraries(cheetah_fuzz_lib PUBLIC Threads::Threads)

# ----------------------------------------------------------------------------
# Helper to Register libFuzzer Executables & Deterministic CTest Smoke Tests
# ----------------------------------------------------------------------------
set(_cheetah_fuzz_targets "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_cheetah_fuzz_asan_opts "detect_leaks=1:halt_on_error=1:abort_on_error=1")
else()
    set(_cheetah_fuzz_asan_opts "halt_on_error=1:abort_on_error=1")
endif()
set(_cheetah_fuzz_ubsan_opts "print_stacktrace=1:halt_on_error=1")
set(_cheetah_fuzz_tsan_opts  "halt_on_error=1:second_deadlock_stack=1")

function(_cheetah_add_fuzzer target_name src_rel)
    set(_src_abs "${_cheetah_fuzz_root}/${src_rel}")
    if(NOT EXISTS "${_src_abs}")
        return()
    endif()
    add_executable(${target_name} "${_src_abs}")
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        UNITY_BUILD OFF
    )
    if(COMMAND _cheetah_disable_ipo_all_configs)
        _cheetah_disable_ipo_all_configs(${target_name})
    endif()
    target_compile_options(${target_name} PRIVATE
        ${CHEETAH_WARN_FLAGS}
        ${CHEETAH_X86_BASELINE_TARGET_FLAGS}
        ${_cheetah_fuzz_compile_items}
    )
    target_link_libraries(${target_name} PRIVATE
        cheetah_fuzz_lib
        ${_cheetah_fuzz_link_items}
    )

    list(APPEND _cheetah_fuzz_targets "${target_name}")
    set(_cheetah_fuzz_targets "${_cheetah_fuzz_targets}" PARENT_SCOPE)

    if(_cheetah_fuzz_is_libfuzzer_driver)
        set(_smoke_dir "${CMAKE_CURRENT_BINARY_DIR}/fuzz_smoke_artifacts/${target_name}")
        file(MAKE_DIRECTORY "${_smoke_dir}")
        if((CHEETAH_BUILD_TESTS OR CHEETAH_BUILD_FUZZERS) AND (NOT DEFINED BUILD_TESTING OR BUILD_TESTING))
            add_test(
                NAME "${target_name}_smoke"
                COMMAND $<TARGET_FILE:${target_name}>
                        "-seed=1"
                        "-runs=${CHEETAH_FUZZ_SMOKE_RUNS}"
                WORKING_DIRECTORY "${_smoke_dir}"
            )
            set_tests_properties("${target_name}_smoke" PROPERTIES
                ENVIRONMENT "ASAN_OPTIONS=${_cheetah_fuzz_asan_opts};UBSAN_OPTIONS=${_cheetah_fuzz_ubsan_opts};TSAN_OPTIONS=${_cheetah_fuzz_tsan_opts}"
            )
        endif()
    endif()
endfunction()

# ----------------------------------------------------------------------------
# Register All 3 Fuzz Targets (enable_testing() at directory scope so CTest *_smoke
# tests register even when -DCHEETAH_BUILD_TESTS=OFF, CH-P2-08)
# ----------------------------------------------------------------------------
if((CHEETAH_BUILD_TESTS OR CHEETAH_BUILD_FUZZERS) AND (NOT DEFINED BUILD_TESTING OR BUILD_TESTING))
    enable_testing()
endif()
_cheetah_add_fuzzer(fuzz_cheetah_c_api fuzz/fuzz_cheetah_c_api.cpp)
_cheetah_add_fuzzer(fuzz_cheetah_codec fuzz/fuzz_cheetah_codec.cpp)
_cheetah_add_fuzzer(fuzz_shard_ec      fuzz/fuzz_shard_ec.cpp)

# ----------------------------------------------------------------------------
# Convenience Target: fuzz_smoke (Deterministic Smoke Run Across All Fuzzers)
# ----------------------------------------------------------------------------
if(_cheetah_fuzz_targets AND _cheetah_fuzz_is_libfuzzer_driver)
    set(_cheetah_fuzz_smoke_cmds "")
    foreach(_ft IN LISTS _cheetah_fuzz_targets)
        set(_smoke_dir "${CMAKE_CURRENT_BINARY_DIR}/fuzz_smoke_artifacts/${_ft}")
        list(APPEND _cheetah_fuzz_smoke_cmds
            COMMAND ${CMAKE_COMMAND} -E chdir "${_smoke_dir}"
                ${CMAKE_COMMAND} -E env
                "ASAN_OPTIONS=${_cheetah_fuzz_asan_opts}"
                "UBSAN_OPTIONS=${_cheetah_fuzz_ubsan_opts}"
                "TSAN_OPTIONS=${_cheetah_fuzz_tsan_opts}"
                $<TARGET_FILE:${_ft}> "-seed=1" "-runs=${CHEETAH_FUZZ_SMOKE_RUNS}"
        )
    endforeach()
    add_custom_target(fuzz_smoke
        ${_cheetah_fuzz_smoke_cmds}
        DEPENDS ${_cheetah_fuzz_targets}
        COMMENT "Running deterministic libFuzzer smoke suite (-seed=1 -runs=${CHEETAH_FUZZ_SMOKE_RUNS}/target)"
        USES_TERMINAL
    )
endif()
