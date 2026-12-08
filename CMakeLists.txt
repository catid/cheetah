cmake_minimum_required(VERSION 3.20)

project(cheetah
    VERSION 2.1.0
    DESCRIPTION "Cheetah-RS: High-Throughput Reed-Solomon Erasure Coding (Direct GFNI + Subfield-Collapsed Tower-LCH)"
    LANGUAGES C CXX
)

include(CheckCXXCompilerFlag)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CHEETAH_BUILD_TESTS "Build Cheetah unit and stress tests" ON)
option(CHEETAH_BUILD_EXAMPLES "Build Cheetah C and C++20 example programs" ON)
option(CHEETAH_BUILD_CLI "Build Cheetah command-line utility (cheetah)" ON)
option(CHEETAH_INSTALL "Enable CMake install targets" ON)
option(CHEETAH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

# ----------------------------------------------------------------------------
# Target Architecture Detection (incl. macOS Universal arm64;x86_64 builds)
# ----------------------------------------------------------------------------
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _cheetah_proc)
set(CHEETAH_ARCH_X86_64 OFF)
set(CHEETAH_ARCH_ARM64 OFF)
set(CHEETAH_ARCH_ARM32 OFF)
set(CHEETAH_MACOS_UNIVERSAL OFF)

if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(FIND CMAKE_OSX_ARCHITECTURES "x86_64" _cheetah_osx_x86_64)
    list(FIND CMAKE_OSX_ARCHITECTURES "arm64" _cheetah_osx_arm64)
    if(_cheetah_osx_x86_64 GREATER_EQUAL 0)
        set(CHEETAH_ARCH_X86_64 ON)
    endif()
    if(_cheetah_osx_arm64 GREATER_EQUAL 0)
        set(CHEETAH_ARCH_ARM64 ON)
    endif()
    if(CHEETAH_ARCH_X86_64 AND CHEETAH_ARCH_ARM64)
        set(CHEETAH_MACOS_UNIVERSAL ON)
    endif()
else()
    if(_cheetah_proc MATCHES "^(x86_64|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(CHEETAH_ARCH_X86_64 ON)
    elseif(_cheetah_proc MATCHES "^(aarch64|arm64)$")
        set(CHEETAH_ARCH_ARM64 ON)
    elseif(_cheetah_proc MATCHES "^arm")
        set(CHEETAH_ARCH_ARM32 ON)
    endif()
endif()

# For set_source_files_properties(... COMPILE_OPTIONS ...): do NOT use SHELL:,
# because Ninja/Makefile generators pass source-file COMPILE_OPTIONS verbatim.
function(_cheetah_wrap_x86_flags out_var)
    set(_wrapped "")
    foreach(_flag IN LISTS ARGN)
        if(CHEETAH_MACOS_UNIVERSAL)
            list(APPEND _wrapped "-Xarch_x86_64" "${_flag}")
        else()
            list(APPEND _wrapped "${_flag}")
        endif()
    endforeach()
    set(${out_var} "${_wrapped}" PARENT_SCOPE)
endfunction()

# For target_compile_options(...): wrap with SHELL: so CMake does not deduplicate
# repeated -Xarch_x86_64 prefixes on universal macOS builds.
function(_cheetah_wrap_x86_target_flags out_var)
    set(_wrapped "")
    foreach(_flag IN LISTS ARGN)
        if(CHEETAH_MACOS_UNIVERSAL)
            list(APPEND _wrapped "SHELL:-Xarch_x86_64 ${_flag}")
        else()
            list(APPEND _wrapped "${_flag}")
        endif()
    endforeach()
    set(${out_var} "${_wrapped}" PARENT_SCOPE)
endfunction()

if(MSVC)
    set(CHEETAH_WARN_FLAGS /W4 /wd4324)
    if(CHEETAH_WARNINGS_AS_ERRORS)
        list(APPEND CHEETAH_WARN_FLAGS /WX)
    endif()
else()
    set(CHEETAH_WARN_FLAGS -Wall -Wextra)
    if(CHEETAH_WARNINGS_AS_ERRORS)
        list(APPEND CHEETAH_WARN_FLAGS -Werror)
    endif()
endif()

# ----------------------------------------------------------------------------
# Zero-SIGILL / Zero-COMDAT-Poisoning Compilation Discipline:
#   - ALL high-level C++ orchestration & STL translation units compile strictly
#     at the platform's baseline ISA (NO AVX/AVX2/GFNI/SSSE3/BMI/POPCNT).
#   - ONLY pure-POD, zero-STL-instantiation, zero-COMDAT leaf kernel .cpp files
#     receive per-file SIMD compiler flags.
# ----------------------------------------------------------------------------
set(CHEETAH_BASELINE_SOURCES
    src/cheetah_cpu.cpp
    src/cheetah.cpp
    src/internal/core/topology.cpp
    src/internal/regime2b/regime2b_tower_lch32.cpp
    src/internal/portable/portable_codecs.cpp
    src/internal/portable/kernels_scalar.cpp
    src/internal/shard_ec/shard_ec.cpp
)

set(CHEETAH_SIMD_LEAF_SOURCES "")
set(CHEETAH_ISA_DEFINES "")
set(CHEETAH_X86_BASELINE_FLAGS "")
set(CHEETAH_X86_BASELINE_TARGET_FLAGS "")

if(CHEETAH_ARCH_X86_64)
    list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_X86_SIMD=1)

    # Native x86-64 orchestration TUs (still compiled at STRICT baseline ISA!).
    list(APPEND CHEETAH_BASELINE_SOURCES
        src/internal/regime0/regime0_direct.cpp
        src/internal/regime1/regime1_gf256_lch.cpp
        src/internal/regime2b/regime2b_tower_lch.cpp
    )

    set(CHEETAH_GFNI_LEAF_SOURCES
        src/internal/regime0/regime0_kernels_gfni.cpp
        src/internal/regime1/regime1_kernels_gfni.cpp
        src/internal/regime2b/regime2b_kernels_gfni.cpp
        src/internal/regime2b/regime2b32_kernels_gfni.cpp
        src/internal/shard_ec/shard_ec_kernels_gfni.cpp
    )
    set(CHEETAH_AVX512_GFNI_LEAF_SOURCES
        src/internal/regime0/regime0_kernels_avx512_gfni.cpp
        src/internal/regime1/regime1_kernels_avx512_gfni.cpp
        src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp
        src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp
        src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp
    )
    set(CHEETAH_AVX2_LEAF_SOURCES
        src/internal/portable/kernels_avx2.cpp
    )
    set(CHEETAH_SSSE3_LEAF_SOURCES
        src/internal/portable/kernels_ssse3.cpp
    )
    list(APPEND CHEETAH_SIMD_LEAF_SOURCES
        ${CHEETAH_GFNI_LEAF_SOURCES}
        ${CHEETAH_AVX2_LEAF_SOURCES}
        ${CHEETAH_SSSE3_LEAF_SOURCES}
    )

    if(MSVC)
        list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_AVX512_GFNI=1)
        list(APPEND CHEETAH_BASELINE_SOURCES
            src/internal/regime0/regime0_direct_avx512.cpp
            src/internal/regime1/regime1_gf256_lch_avx512.cpp
            src/internal/regime2b/regime2b_tower_lch_avx512.cpp
        )
        list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_GFNI_LEAF_SOURCES})
        check_cxx_compiler_flag("/arch:SSE2" _cheetah_msvc_has_arch_sse2)
        if(_cheetah_msvc_has_arch_sse2)
            set_source_files_properties(${CHEETAH_BASELINE_SOURCES} ${CHEETAH_SSSE3_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "/arch:SSE2"
            )
            set(CHEETAH_X86_BASELINE_TARGET_FLAGS "/arch:SSE2")
        endif()
        set_source_files_properties(${CHEETAH_GFNI_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
            COMPILE_DEFINITIONS "CHEETAH_ENABLE_GFNI=1"
        )
        set_source_files_properties(${CHEETAH_AVX512_GFNI_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX512"
            COMPILE_DEFINITIONS "CHEETAH_ENABLE_GFNI=1;CHEETAH_ENABLE_AVX512_GFNI=1;CHEETAH_ALLOW_AVX512_LEAF=1"
        )
        set_source_files_properties(${CHEETAH_AVX2_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
        )
    else()
        # Explicitly pin ALL orchestration TUs to strict baseline x86-64 (SSE2 only),
        # overriding any inherited -march=haswell / -march=native in CMAKE_CXX_FLAGS.
        set(_cheetah_x86_baseline_raw
            -march=x86-64
            -mtune=generic
            -mno-sse3
            -mno-ssse3
            -mno-sse4.1
            -mno-sse4.2
            -mno-avx
            -mno-avx2
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
            -mno-gfni
            -mno-lzcnt
            -mno-bmi
            -mno-bmi2
            -mno-popcnt
            -mno-fma
            -mno-f16c
        )
        _cheetah_wrap_x86_flags(CHEETAH_X86_BASELINE_FLAGS ${_cheetah_x86_baseline_raw})
        _cheetah_wrap_x86_target_flags(CHEETAH_X86_BASELINE_TARGET_FLAGS ${_cheetah_x86_baseline_raw})
        set_source_files_properties(${CHEETAH_BASELINE_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_X86_BASELINE_FLAGS}"
        )

        # Strict VEX AVX2 + VEX GFNI (16 YMMs, zero EVEX / AVX-512).
        set(_cheetah_gfni_raw
            -march=x86-64
            -mavx2
            -mgfni
            -mbmi
            -mbmi2
            -mpopcnt
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
        )
        set(CHEETAH_TUNE_FLAG "")
        if(NOT CHEETAH_MACOS_UNIVERSAL)
            foreach(_tune znver5 znver4 znver3 generic)
                check_cxx_compiler_flag("-mtune=${_tune}" _has_tune_${_tune})
                if(_has_tune_${_tune})
                    set(CHEETAH_TUNE_FLAG "-mtune=${_tune}")
                    break()
                endif()
            endforeach()
        endif()
        if(CHEETAH_TUNE_FLAG)
            list(APPEND _cheetah_gfni_raw "${CHEETAH_TUNE_FLAG}")
        endif()
        _cheetah_wrap_x86_flags(CHEETAH_GFNI_FLAGS ${_cheetah_gfni_raw})
        list(APPEND CHEETAH_GFNI_FLAGS -fno-exceptions)
        set_source_files_properties(${CHEETAH_GFNI_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_GFNI_FLAGS}"
        )

        # Isolated 512-bit AVX-512F/BW/VL + GFNI leaf TUs (32 ZMMs, VPTERNLOGD, 64B NT stores).
        if(CHEETAH_MACOS_UNIVERSAL)
            check_cxx_compiler_flag(
                "-Xarch_x86_64 -mavx512f -Xarch_x86_64 -mavx512bw -Xarch_x86_64 -mavx512vl -Xarch_x86_64 -mgfni"
                _cheetah_has_avx512_gfni_flags
            )
        else()
            check_cxx_compiler_flag("-mavx512f -mavx512bw -mavx512vl -mgfni" _cheetah_has_avx512_gfni_flags)
        endif()
        if(_cheetah_has_avx512_gfni_flags)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_AVX512_GFNI=1)
            set(CHEETAH_AVX512_BASELINE_WRAPPERS
                src/internal/regime0/regime0_direct_avx512.cpp
                src/internal/regime1/regime1_gf256_lch_avx512.cpp
                src/internal/regime2b/regime2b_tower_lch_avx512.cpp
            )
            list(APPEND CHEETAH_BASELINE_SOURCES ${CHEETAH_AVX512_BASELINE_WRAPPERS})
            set_source_files_properties(${CHEETAH_AVX512_BASELINE_WRAPPERS} PROPERTIES
                COMPILE_OPTIONS "${CHEETAH_X86_BASELINE_FLAGS}"
            )
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_GFNI_LEAF_SOURCES})
            set(_cheetah_avx512_gfni_raw
                -march=x86-64
                -mavx2
                -mavx512f
                -mavx512bw
                -mavx512vl
                -mgfni
                -mbmi
                -mbmi2
                -mpopcnt
                -mno-avx512dq
                -mno-avx512cd
                -mno-avx512vbmi
                -mno-avx512vbmi2
            )
            if(CHEETAH_TUNE_FLAG)
                list(APPEND _cheetah_avx512_gfni_raw "${CHEETAH_TUNE_FLAG}")
            endif()
            _cheetah_wrap_x86_flags(CHEETAH_AVX512_GFNI_FLAGS ${_cheetah_avx512_gfni_raw})
            list(APPEND CHEETAH_AVX512_GFNI_FLAGS -fno-exceptions)
            set_source_files_properties(${CHEETAH_AVX512_GFNI_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "${CHEETAH_AVX512_GFNI_FLAGS}"
                COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
            )
        endif()

        # Pure AVX2 (NO GFNI, NO BMI/BMI2/POPCNT/LZCNT, NO AVX-512) for Haswell/Skylake/Zen 1-3.
        _cheetah_wrap_x86_flags(CHEETAH_AVX2_ONLY_FLAGS
            -march=x86-64
            -mavx2
            -mno-gfni
            -mno-bmi
            -mno-bmi2
            -mno-popcnt
            -mno-lzcnt
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
        )
        list(APPEND CHEETAH_AVX2_ONLY_FLAGS -fno-exceptions)
        set_source_files_properties(${CHEETAH_AVX2_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_AVX2_ONLY_FLAGS}"
        )

        # Pure SSSE3 (NO SSE4/AVX/AVX2/AVX-512/GFNI/LZCNT/BMI/POPCNT) for Core 2 / Nehalem / Sandy Bridge.
        _cheetah_wrap_x86_flags(CHEETAH_SSSE3_ONLY_FLAGS
            -march=x86-64
            -mssse3
            -mno-sse4.1
            -mno-sse4.2
            -mno-avx
            -mno-avx2
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
            -mno-gfni
            -mno-lzcnt
            -mno-bmi
            -mno-bmi2
            -mno-popcnt
        )
        list(APPEND CHEETAH_SSSE3_ONLY_FLAGS -fno-exceptions)
        set_source_files_properties(${CHEETAH_SSSE3_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_SSSE3_ONLY_FLAGS}"
        )
    endif()
endif()

if(CHEETAH_ARCH_ARM64)
    list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_NEON=1)
    list(APPEND CHEETAH_SIMD_LEAF_SOURCES src/internal/portable/kernels_neon.cpp)
elseif(CHEETAH_ARCH_ARM32)
    check_cxx_compiler_flag("-mfpu=neon" _cheetah_has_arm32_neon)
    if(_cheetah_has_arm32_neon)
        list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_NEON=1)
        set(CHEETAH_NEON_LEAF_SOURCES src/internal/portable/kernels_neon.cpp)
        set_source_files_properties(${CHEETAH_NEON_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "-mfpu=neon"
        )
        list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_LEAF_SOURCES})
    endif()
endif()

add_library(cheetah
    ${CHEETAH_BASELINE_SOURCES}
    ${CHEETAH_SIMD_LEAF_SOURCES}
)
add_library(cheetah::cheetah ALIAS cheetah)

target_compile_definitions(cheetah PRIVATE ${CHEETAH_ISA_DEFINES})
if(BUILD_SHARED_LIBS AND (WIN32 OR CYGWIN))
    target_compile_definitions(cheetah
        PRIVATE CHEETAH_BUILDING_DLL
        INTERFACE CHEETAH_USING_DLL
    )
endif()
target_compile_features(cheetah PUBLIC cxx_std_20)
set_target_properties(cheetah PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(cheetah
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
)

if(MSVC)
    target_compile_options(cheetah
        PRIVATE
            ${CHEETAH_WARN_FLAGS}
            $<$<CONFIG:Release>:/O2>
            $<$<CONFIG:RelWithDebInfo>:/O2>
    )
else()
    target_compile_options(cheetah
        PRIVATE
            ${CHEETAH_WARN_FLAGS}
            $<$<CONFIG:Release>:-O3>
            $<$<CONFIG:RelWithDebInfo>:-O3>
    )
endif()

target_link_libraries(cheetah PUBLIC Threads::Threads)

if(CHEETAH_BUILD_EXAMPLES)
    add_executable(cheetah_basic_c_api examples/basic_c_api.cpp)
    target_link_libraries(cheetah_basic_c_api PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_basic_c_api PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS})

    add_executable(cheetah_cpp_example examples/cpp_example.cpp)
    target_link_libraries(cheetah_cpp_example PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_cpp_example PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS})

    add_executable(cheetah_multithreaded_example examples/multithreaded_example.cpp)
    target_link_libraries(cheetah_multithreaded_example PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_multithreaded_example PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS})
endif()

if(CHEETAH_BUILD_CLI)
    add_executable(cheetah_cli tools/cheetah_cli.cpp)
    set_target_properties(cheetah_cli PROPERTIES
        OUTPUT_NAME cheetah
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_link_libraries(cheetah_cli PRIVATE cheetah::cheetah)
    if(MSVC)
        target_compile_options(cheetah_cli PRIVATE
            ${CHEETAH_WARN_FLAGS}
            ${CHEETAH_X86_BASELINE_TARGET_FLAGS}
            $<$<CONFIG:Release>:/O2>
            $<$<CONFIG:RelWithDebInfo>:/O2>
        )
    else()
        target_compile_options(cheetah_cli PRIVATE
            ${CHEETAH_WARN_FLAGS}
            ${CHEETAH_X86_BASELINE_TARGET_FLAGS}
            $<$<CONFIG:Release>:-O3>
            $<$<CONFIG:RelWithDebInfo>:-O3>
        )
    endif()
endif()

if(CHEETAH_BUILD_TESTS)
    enable_testing()

    # Pure C11 header verification (ensures include/cheetah.h compiles cleanly in C11).
    add_executable(cheetah_c11_api_test tests/cheetah_c11_test.c)
    set_target_properties(cheetah_c11_api_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        LINKER_LANGUAGE CXX
    )
    target_link_libraries(cheetah_c11_api_test PRIVATE cheetah::cheetah)
    if(MSVC)
        target_compile_options(cheetah_c11_api_test PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS})
    else()
        target_compile_options(cheetah_c11_api_test PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} -Wpedantic)
    endif()
    add_test(NAME cheetah_c11_api_test COMMAND cheetah_c11_api_test)

    add_executable(cheetah_tests tests/cheetah_tests.cpp)
    target_link_libraries(cheetah_tests PRIVATE cheetah::cheetah)
    if(MSVC)
        target_compile_options(cheetah_tests PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} $<$<CONFIG:Release>:/O2>)
    else()
        target_compile_options(cheetah_tests PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} $<$<CONFIG:Release>:-O3>)
    endif()
    add_test(NAME cheetah_tests COMMAND cheetah_tests)

    # Whitebox internal tests (capped Mini-LCH spillover, L2 staging & direct-NT selectors).
    # Keeps cheetah_tests strictly public-API while linking internal symbols cleanly even on
    # hidden-visibility shared libraries and Windows DLL builds.
    if(BUILD_SHARED_LIBS)
        add_library(cheetah_internal_static STATIC
            ${CHEETAH_BASELINE_SOURCES}
            ${CHEETAH_SIMD_LEAF_SOURCES}
        )
        target_compile_definitions(cheetah_internal_static PRIVATE ${CHEETAH_ISA_DEFINES})
        target_compile_features(cheetah_internal_static PUBLIC cxx_std_20)
        set_target_properties(cheetah_internal_static PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
            POSITION_INDEPENDENT_CODE ON
        )
        target_include_directories(cheetah_internal_static
            PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
        )
        if(MSVC)
            target_compile_options(cheetah_internal_static PRIVATE ${CHEETAH_WARN_FLAGS} $<$<CONFIG:Release>:/O2> $<$<CONFIG:RelWithDebInfo>:/O2>)
        else()
            target_compile_options(cheetah_internal_static PRIVATE ${CHEETAH_WARN_FLAGS} $<$<CONFIG:Release>:-O3> $<$<CONFIG:RelWithDebInfo>:-O3>)
        endif()
        target_link_libraries(cheetah_internal_static PUBLIC Threads::Threads)
        set(_cheetah_internal_test_lib cheetah_internal_static)
    else()
        set(_cheetah_internal_test_lib cheetah)
    endif()
    add_executable(cheetah_internal_tests tests/cheetah_internal_tests.cpp)
    target_link_libraries(cheetah_internal_tests PRIVATE ${_cheetah_internal_test_lib})
    target_include_directories(cheetah_internal_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/internal)
    target_compile_definitions(cheetah_internal_tests PRIVATE ${CHEETAH_ISA_DEFINES})
    if(MSVC)
        target_compile_options(cheetah_internal_tests PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} $<$<CONFIG:Release>:/O2>)
    else()
        target_compile_options(cheetah_internal_tests PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} $<$<CONFIG:Release>:-O3>)
    endif()
    add_test(NAME cheetah_internal_tests COMMAND cheetah_internal_tests)

    if(CHEETAH_BUILD_CLI)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(
                NAME cheetah_cli_test
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cheetah_cli_test.py
                        $<TARGET_FILE:cheetah_cli>
            )
        endif()
    endif()
endif()

if(CHEETAH_INSTALL)
    install(TARGETS cheetah
        EXPORT cheetahTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    if(CHEETAH_BUILD_CLI)
        install(TARGETS cheetah_cli
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()
    install(FILES
        include/cheetah.h
        include/cheetah.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(EXPORT cheetahTargets
        FILE cheetahTargets.cmake
        NAMESPACE cheetah::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cheetah
    )
    configure_package_config_file(
        cmake/cheetahConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cheetah
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cheetah
    )

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(CHEETAH_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(CHEETAH_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    else()
        file(RELATIVE_PATH _cheetah_pc_rel_prefix
            "/${CMAKE_INSTALL_LIBDIR}/pkgconfig"
            "/")
        string(REGEX REPLACE "/$" "" _cheetah_pc_rel_prefix "${_cheetah_pc_rel_prefix}")
        set(CHEETAH_PC_PREFIX "\${pcfiledir}/${_cheetah_pc_rel_prefix}")
        set(CHEETAH_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(CHEETAH_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    else()
        set(CHEETAH_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    set(_cheetah_pc_private_list "")
    if(NOT MSVC)
        set(_cheetah_pc_has_cxx_rt FALSE)
        foreach(_imp_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
            if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+|m|pthread|atomic)$")
                list(APPEND _cheetah_pc_private_list "-l${_imp_lib}")
                if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+)$")
                    set(_cheetah_pc_has_cxx_rt TRUE)
                endif()
            endif()
        endforeach()
        # Multi-arch Apple builds clear CMAKE_CXX_IMPLICIT_LINK_LIBRARIES; always
        # ensure a C++ standard library is present before adding thread/math flags.
        if(NOT _cheetah_pc_has_cxx_rt)
            if(APPLE)
                list(APPEND _cheetah_pc_private_list "-lc++")
            elseif(UNIX OR MINGW)
                list(APPEND _cheetah_pc_private_list "-lstdc++")
            endif()
        endif()
        if(CMAKE_THREAD_LIBS_INIT)
            list(APPEND _cheetah_pc_private_list "${CMAKE_THREAD_LIBS_INIT}")
        elseif(UNIX OR MINGW)
            list(APPEND _cheetah_pc_private_list "-lpthread")
        endif()
        if((UNIX AND NOT APPLE) OR MINGW)
            list(APPEND _cheetah_pc_private_list "-lm")
        endif()
        list(REMOVE_DUPLICATES _cheetah_pc_private_list)
    endif()
    string(JOIN " " CHEETAH_PC_LIBS_PRIVATE ${_cheetah_pc_private_list})
    configure_file(
        cmake/cheetah.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah.pc
        @ONLY
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
endif()
