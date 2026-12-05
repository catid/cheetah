cmake_minimum_required(VERSION 3.20)

project(cheetah
    VERSION 1.0.0
    DESCRIPTION "Cheetah-RS: High-Throughput AVX2+GFNI Reed-Solomon Erasure Coding (FAFFT + Subfield-Collapsed Tower-LCH)"
    LANGUAGES C CXX
)

include(CheckCXXCompilerFlag)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CHEETAH_BUILD_TESTS "Build Cheetah unit and stress tests" ON)
option(CHEETAH_BUILD_EXAMPLES "Build Cheetah C and C++20 example programs" ON)
option(CHEETAH_INSTALL "Enable CMake install targets" ON)
option(CHEETAH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

# Strict VEX AVX2 + VEX GFNI ISA flags:
#   - 16 YMM registers (ymm0..ymm15), zero EVEX / AVX-512 assumptions.
set(CHEETAH_SIMD_FLAGS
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
)

# Best-effort microarchitecture tuning (strictly non-AVX-512).
set(CHEETAH_TUNE_FLAG "")
foreach(_tune znver5 znver4 znver3 generic)
    check_cxx_compiler_flag("-mtune=${_tune}" _has_tune_${_tune})
    if(_has_tune_${_tune})
        set(CHEETAH_TUNE_FLAG "-mtune=${_tune}")
        break()
    endif()
endforeach()

set(CHEETAH_WARN_FLAGS -Wall -Wextra)
if(CHEETAH_WARNINGS_AS_ERRORS)
    list(APPEND CHEETAH_WARN_FLAGS -Werror)
endif()

set(CHEETAH_SIMD_SOURCES
    src/cheetah.cpp
    src/internal/core/topology.cpp
    src/internal/regime0/regime0_direct.cpp
    src/internal/regime1/regime1_gf256_lch.cpp
    src/internal/regime2a/gf8_lch_kernels.cpp
    src/internal/regime2a/variant3a_codec.cpp
    src/internal/regime2a/variant3b_codec.cpp
    src/internal/regime2a/variant4b_codec.cpp
    src/internal/regime2a/regime2a_factory.cpp
    src/internal/regime2b/regime2b_tower_lch.cpp
)

# CPUID / XGETBV detection MUST NOT use AVX/AVX2/GFNI instructions so
# cheetah_init() returns CHEETAH_PLATFORM_UNSUPPORTED safely on older CPUs.
set(CHEETAH_SCALAR_SOURCES
    src/cheetah_cpu.cpp
)

set_source_files_properties(${CHEETAH_SIMD_SOURCES} PROPERTIES
    COMPILE_OPTIONS "${CHEETAH_SIMD_FLAGS};${CHEETAH_TUNE_FLAG}"
)

set_source_files_properties(${CHEETAH_SCALAR_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-mno-avx;-mno-avx2;-mno-gfni;-mno-bmi;-mno-bmi2"
)

add_library(cheetah
    ${CHEETAH_SCALAR_SOURCES}
    ${CHEETAH_SIMD_SOURCES}
)
add_library(cheetah::cheetah ALIAS cheetah)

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

target_compile_options(cheetah
    PRIVATE
        ${CHEETAH_WARN_FLAGS}
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
)

target_link_libraries(cheetah PUBLIC Threads::Threads)

if(CHEETAH_BUILD_EXAMPLES)
    add_executable(cheetah_basic_c_api examples/basic_c_api.cpp)
    target_link_libraries(cheetah_basic_c_api PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_basic_c_api PRIVATE ${CHEETAH_WARN_FLAGS})

    add_executable(cheetah_cpp_example examples/cpp_example.cpp)
    target_link_libraries(cheetah_cpp_example PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_cpp_example PRIVATE ${CHEETAH_WARN_FLAGS})

    add_executable(cheetah_multithreaded_example examples/multithreaded_example.cpp)
    target_link_libraries(cheetah_multithreaded_example PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_multithreaded_example PRIVATE ${CHEETAH_WARN_FLAGS})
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
    target_compile_options(cheetah_c11_api_test PRIVATE ${CHEETAH_WARN_FLAGS} -Wpedantic)
    add_test(NAME cheetah_c11_api_test COMMAND cheetah_c11_api_test)

    add_executable(cheetah_tests tests/cheetah_tests.cpp)
    target_link_libraries(cheetah_tests PRIVATE cheetah::cheetah)
    target_compile_options(cheetah_tests PRIVATE
        ${CHEETAH_WARN_FLAGS}
        $<$<CONFIG:Release>:-O3>
    )
    add_test(NAME cheetah_tests COMMAND cheetah_tests)
endif()

if(CHEETAH_INSTALL)
    install(TARGETS cheetah
        EXPORT cheetahTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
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
endif()
