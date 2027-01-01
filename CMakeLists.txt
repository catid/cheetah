cmake_minimum_required(VERSION 3.20)

# The NDK chooses its runtime during project(). Avoid embedding libc++abi
# and libunwind in the Android shared library. Honor explicit toolchain choices.
if(BUILD_SHARED_LIBS AND NOT DEFINED ANDROID_STL AND NOT DEFINED CMAKE_ANDROID_STL_TYPE
   AND (ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "Android" OR CMAKE_TOOLCHAIN_FILE MATCHES "android[.]toolchain[.]cmake$"))
    set(ANDROID_STL c++_shared)
    set(CMAKE_ANDROID_STL_TYPE c++_shared)
endif()

# Versioning axes:
#   - Shared-library SONAME / CMake VERSION: 3.2.0 (SOVERSION 3 => libcheetah.so.3, CHEETAH_2.0 + CHEETAH_2.1 ABI)
#   - ELF symbol-version nodes (cmake/cheetah.map): 30 total exports (27 CHEETAH_2.0 + 3 CHEETAH_2.1)
project(cheetah
    VERSION 3.2.0
    DESCRIPTION "Cheetah-RS: High-Throughput Reed-Solomon Erasure Coding (Direct GFNI + Subfield-Collapsed Tower-LCH)"
    LANGUAGES C CXX
)

include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_cheetah_default_host_bins ON)
if(ANDROID OR CMAKE_SYSTEM_NAME MATCHES "^(iOS|tvOS|visionOS|watchOS)$")
    set(_cheetah_default_host_bins OFF)
endif()
set(_cheetah_default_16k OFF)
if(ANDROID)
    set(_cheetah_default_16k ON)
endif()
option(CHEETAH_ANDROID_16K_PAGES "Align ELF LOAD segments to >= 16 KiB for Android 15+ (64 KiB on Linux AArch64)" ${_cheetah_default_16k})
option(CHEETAH_BUILD_TESTS "Build Cheetah unit and stress tests" ${_cheetah_default_host_bins})
option(CHEETAH_BUILD_EXAMPLES "Build Cheetah C and C++20 example programs" ${_cheetah_default_host_bins})
option(CHEETAH_BUILD_CLI "Build Cheetah command-line utility (cheetah)" ${_cheetah_default_host_bins})

if(CMAKE_SYSTEM_NAME STREQUAL "iOS" AND DEFINED CMAKE_OSX_DEPLOYMENT_TARGET
   AND NOT "${CMAKE_OSX_DEPLOYMENT_TARGET}" STREQUAL ""
   AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS "14.0")
    message(FATAL_ERROR "Cheetah requires iOS >= 14.0 (CMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET})")
endif()
option(CHEETAH_BUILD_PGO_TRAIN "Build Cheetah multi-ISA PGO training driver (pgo_train_cheetah)" OFF)
option(CHEETAH_INSTALL "Enable CMake install targets" ON)
option(CHEETAH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
option(CHEETAH_ENABLE_POOL_DIAG "Enable opt-in thread-pool wakeup diagnostics (Hooks-OFF by default)" OFF)
if(DEFINED CHEETAH_WASM_SIMD128 AND NOT DEFINED CHEETAH_ENABLE_WASM_SIMD128)
    set(CHEETAH_ENABLE_WASM_SIMD128 "${CHEETAH_WASM_SIMD128}" CACHE BOOL "Enable WebAssembly SIMD128 (-msimd128) kernel TU on wasm32/wasm64" FORCE)
endif()
option(CHEETAH_ENABLE_WASM_SIMD128 "Enable WebAssembly SIMD128 (-msimd128) kernel TU on wasm32/wasm64" ON)
option(CHEETAH_WASM_RELAXED_SIMD "Enable opt-in WebAssembly Relaxed SIMD (-mrelaxed-simd) in SIMD128 leaf TU" OFF)
set(CHEETAH_PGO_MODE "OFF" CACHE STRING "Deterministic -fno-lto PGO mode: OFF, GENERATE (or GEN), or USE")
set_property(CACHE CHEETAH_PGO_MODE PROPERTY STRINGS OFF GENERATE GEN USE)
set(CHEETAH_PGO_DIR "" CACHE PATH "Directory for PGO profile data (.gcda for GCC, .profraw/merged.profdata for Clang)")
set(CHEETAH_PGO_PROFILE "" CACHE FILEPATH "Optional explicit Clang merged .profdata path for CHEETAH_PGO_MODE=USE (defaults to <CHEETAH_PGO_DIR>/merged.profdata)")
option(CHEETAH_PGO_EXCLUDE_ZMM_LEAVES "Omit PGO flags on AVX-512 ZMM leaf kernel TUs to prevent ZMM register spills" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ----------------------------------------------------------------------------
# Target Architecture Detection (incl. macOS Universal & Visual Studio -A Cross)
# Precedence: Apple CMAKE_OSX_ARCHITECTURES -> Visual Studio platform
# (CMAKE_VS_PLATFORM_NAME / CMAKE_GENERATOR_PLATFORM / MSVC_CXX_ARCHITECTURE_ID)
# -> CMAKE_SYSTEM_PROCESSOR (which can name the HOST on VS cross-builds).
# ----------------------------------------------------------------------------
set(_cheetah_proc_raw "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_VS_PLATFORM_NAME)
    set(_cheetah_proc_raw "${CMAKE_VS_PLATFORM_NAME}")
elseif(CMAKE_GENERATOR_PLATFORM)
    set(_cheetah_proc_raw "${CMAKE_GENERATOR_PLATFORM}")
elseif(MSVC AND MSVC_CXX_ARCHITECTURE_ID)
    set(_cheetah_proc_raw "${MSVC_CXX_ARCHITECTURE_ID}")
endif()
string(TOLOWER "${_cheetah_proc_raw}" _cheetah_proc)

set(CHEETAH_ARCH_X86_64 OFF)
set(CHEETAH_ARCH_ARM64 OFF)
set(CHEETAH_ARCH_ARM32 OFF)
set(CHEETAH_ARCH_WASM32 OFF)
set(CHEETAH_MACOS_UNIVERSAL OFF)
set(_cheetah_x86_other OFF)
set(_cheetah_osx_x86_arches "")
set(_cheetah_osx_arm_arches "")

if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    foreach(_osx_arch IN LISTS CMAKE_OSX_ARCHITECTURES)
        string(TOLOWER "${_osx_arch}" _osx_arch_lc)
        if(_osx_arch_lc MATCHES "^(x86_64|x86_64h)$")
            set(CHEETAH_ARCH_X86_64 ON)
            list(APPEND _cheetah_osx_x86_arches "${_osx_arch}")
        elseif(_osx_arch_lc MATCHES "^(arm64|arm64e)$")
            set(CHEETAH_ARCH_ARM64 ON)
            list(APPEND _cheetah_osx_arm_arches "${_osx_arch_lc}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _cheetah_osx_x86_arches)
    if(CHEETAH_ARCH_X86_64 AND CHEETAH_ARCH_ARM64)
        set(CHEETAH_MACOS_UNIVERSAL ON)
    endif()
elseif(APPLE AND "${_cheetah_proc}" STREQUAL "" AND CMAKE_SYSTEM_NAME MATCHES "^(iOS|tvOS|visionOS|watchOS)$")
    set(CHEETAH_ARCH_ARM64 ON)
else()
    if(EMSCRIPTEN OR _cheetah_proc MATCHES "^(wasm32|wasm64|wasm)$" OR CMAKE_SYSTEM_NAME MATCHES "^(WASI|Emscripten)$")
        set(CHEETAH_ARCH_WASM32 ON)
    elseif(_cheetah_proc MATCHES "^(x86_64|x86_64h|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(CHEETAH_ARCH_X86_64 ON)
    elseif(_cheetah_proc MATCHES "^(aarch64|arm64|arm64e)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(CHEETAH_ARCH_ARM64 ON)
    elseif(_cheetah_proc MATCHES "^(arm|aarch64|arm64)" AND CMAKE_SIZEOF_VOID_P EQUAL 4)
        set(CHEETAH_ARCH_ARM32 ON)
    elseif(_cheetah_proc MATCHES "^arm")
        set(CHEETAH_ARCH_ARM32 ON)
    elseif(_cheetah_proc MATCHES "^(i[3-6]86|x86|win32|x86_64|x86_64h|amd64|x64)$")
        set(_cheetah_x86_other ON)
    endif()
endif()

if(CHEETAH_ARCH_WASM32)
    find_package(Threads QUIET)
else()
    find_package(Threads REQUIRED)
endif()

# For set_source_files_properties(... COMPILE_OPTIONS ...): do NOT use SHELL:,
# because Ninja/Makefile generators pass source-file COMPILE_OPTIONS verbatim.
# Handles Apple universal slices (x86_64 and/or x86_64h) and Windows clang-cl (/clang:).
function(_cheetah_wrap_x86_flags_for compiler_id out_var)
    set(_wrapped "")
    set(_is_clang_cl FALSE)
    if(MSVC AND compiler_id MATCHES "Clang")
        set(_is_clang_cl TRUE)
    endif()
    foreach(_flag IN LISTS ARGN)
        if(_is_clang_cl)
            if(_flag MATCHES "^-mtune=")
                continue()
            endif()
            list(APPEND _wrapped "/clang:${_flag}")
        elseif(CHEETAH_MACOS_UNIVERSAL)
            foreach(_x86_arch IN LISTS _cheetah_osx_x86_arches)
                list(APPEND _wrapped "-Xarch_${_x86_arch}" "${_flag}")
            endforeach()
        else()
            list(APPEND _wrapped "${_flag}")
        endif()
    endforeach()
    if(_is_clang_cl)
        list(APPEND _wrapped -Wno-error=unused-command-line-argument)
    endif()
    set(${out_var} "${_wrapped}" PARENT_SCOPE)
endfunction()

# For target_compile_options(...): wrap with SHELL: so CMake does not deduplicate
# repeated -Xarch_<arch> prefixes on universal macOS builds.
function(_cheetah_wrap_x86_target_flags_for compiler_id out_var)
    set(_wrapped "")
    set(_is_clang_cl FALSE)
    if(MSVC AND compiler_id MATCHES "Clang")
        set(_is_clang_cl TRUE)
    endif()
    foreach(_flag IN LISTS ARGN)
        if(_is_clang_cl)
            if(_flag MATCHES "^-mtune=")
                continue()
            endif()
            list(APPEND _wrapped "/clang:${_flag}")
        elseif(CHEETAH_MACOS_UNIVERSAL)
            foreach(_x86_arch IN LISTS _cheetah_osx_x86_arches)
                list(APPEND _wrapped "SHELL:-Xarch_${_x86_arch} ${_flag}")
            endforeach()
        else()
            list(APPEND _wrapped "${_flag}")
        endif()
    endforeach()
    if(_is_clang_cl)
        list(APPEND _wrapped -Wno-error=unused-command-line-argument)
    endif()
    set(${out_var} "${_wrapped}" PARENT_SCOPE)
endfunction()

function(_cheetah_wrap_x86_flags out_var)
    _cheetah_wrap_x86_flags_for("${CMAKE_CXX_COMPILER_ID}" _res ${ARGN})
    set(${out_var} "${_res}" PARENT_SCOPE)
endfunction()

function(_cheetah_wrap_x86_target_flags out_var)
    _cheetah_wrap_x86_target_flags_for("${CMAKE_CXX_COMPILER_ID}" _res ${ARGN})
    set(${out_var} "${_res}" PARENT_SCOPE)
endfunction()

# Collect active C/C++ flag variables across standard and custom build configs.
function(_cheetah_collect_flag_vars out_var)
    set(_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        if(NOT "${_cfg}" STREQUAL "")
            string(TOUPPER "${_cfg}" _cfg_uc)
            list(APPEND _cfgs "${_cfg_uc}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _cfgs)
    set(_vars CMAKE_CXX_FLAGS CMAKE_C_FLAGS)
    foreach(_cfg_uc IN LISTS _cfgs)
        list(APPEND _vars "CMAKE_CXX_FLAGS_${_cfg_uc}" "CMAKE_C_FLAGS_${_cfg_uc}")
    endforeach()
    set(${out_var} "${_vars}" PARENT_SCOPE)
endfunction()

function(_cheetah_tokenize_windows_flags raw_flags out_toks)
    string(REPLACE "[" "_CH_LBR_" _s "${raw_flags}")
    string(REPLACE "]" "_CH_RBR_" _s "${_s}")
    string(REPLACE ";" "_CH_SEMI_" _s "${_s}")
    separate_arguments(_toks WINDOWS_COMMAND "${_s}")
    string(REPLACE "\\" "_CH_BSL_" _toks "${_toks}")
    set(${out_toks} "${_toks}" PARENT_SCOPE)
endfunction()

# BUG-02: GNU as's -msse2avx (forwarded via -Wa, / -Xassembler / --for-assembler)
# VEX-encodes legacy SSE regardless of compiler flags (-mno-sse2avx cannot cancel it):
# reject it on every x86 configuration while keeping benign flags like
# `-Wa,--defsym,sse2avx=1` legal.
function(_cheetah_check_assembler_option _var _opt)
    if(_opt MATCHES "^--?msse2")
        message(FATAL_ERROR
            "${_var} forwards '${_opt}' to the assembler, which VEX-encodes "
            "strict-baseline (SSE2-only) Cheetah TUs; remove it")
    endif()
endfunction()

function(_cheetah_check_assembler_flags _var _flags)
    if("${_flags}" STREQUAL "")
        return()
    endif()
    # Unwrap CMake SHELL: prefixes and generator-expression wrappers (e.g.
    # $<$<CONFIG:Release>:-Wa,-msse2avx>, SHELL:-Xassembler -msse2avx, /clang:-Wa,-msse2avx)
    # so directory COMPILE_OPTIONS and config-conditional flags cannot bypass validation.
    set(_s "${_flags}")
    string(REPLACE "SHELL:" " " _s "${_s}")
    if(_s MATCHES "\\$<")
        string(REPLACE "$<" " " _s "${_s}")
        string(REPLACE ">" " " _s "${_s}")
        string(REGEX REPLACE ":([ \t]*(\"|-|/clang:))" " \\1" _s "${_s}")
        string(REGEX REPLACE ",([ \t]*(\"|-Wa,|-Xassembler|--for-a|/clang:))" " \\1" _s "${_s}")
    endif()
    string(REPLACE "[" "_CH_LBR_" _s "${_s}")
    string(REPLACE "]" "_CH_RBR_" _s "${_s}")
    string(REPLACE ";" "_CH_SEMI_" _s "${_s}")
    if(CMAKE_HOST_WIN32)
        separate_arguments(_toks WINDOWS_COMMAND "${_s}")
    else()
        separate_arguments(_toks UNIX_COMMAND "${_s}")
    endif()
    string(REPLACE "\\" "_CH_BSL_" _toks "${_toks}")
    set(_sep_operand FALSE)
    foreach(_tok IN LISTS _toks)
        string(REGEX REPLACE "^/clang:" "" _tok "${_tok}")
        if(_sep_operand)
            _cheetah_check_assembler_option("${_var}" "${_tok}")
        endif()
        if(_tok MATCHES "^-Wa,(.*)$")
            string(REPLACE "," ";" _parts "${CMAKE_MATCH_1}")
            foreach(_part IN LISTS _parts)
                _cheetah_check_assembler_option("${_var}" "${_part}")
            endforeach()
        elseif(_tok MATCHES "^--for-a[a-z]*=(.*)$")
            _cheetah_check_assembler_option("${_var}" "${CMAKE_MATCH_1}")
        endif()
        if(_tok STREQUAL "-Xassembler" OR _tok MATCHES "^--for-a(s(s(e(m(b(l(er?)?)?)?)?)?)?)?$")
            set(_sep_operand TRUE)
        else()
            set(_sep_operand FALSE)
        endif()
    endforeach()
endfunction()

if((NOT MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_C_COMPILER_ID MATCHES "Clang") AND
   (CHEETAH_ARCH_X86_64 OR _cheetah_x86_other OR CHEETAH_MACOS_UNIVERSAL))
    set(_cheetah_asm_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        if(NOT "${_cfg}" STREQUAL "")
            string(TOUPPER "${_cfg}" _cfg_uc)
            list(APPEND _cheetah_asm_cfgs "${_cfg_uc}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _cheetah_asm_cfgs)
    _cheetah_check_assembler_flags(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    _cheetah_check_assembler_flags(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    foreach(_cfg_uc IN LISTS _cheetah_asm_cfgs)
        _cheetah_check_assembler_flags(
            "CMAKE_CXX_FLAGS + CMAKE_CXX_FLAGS_${_cfg_uc}"
            "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_cfg_uc}}")
        _cheetah_check_assembler_flags(
            "CMAKE_C_FLAGS + CMAKE_C_FLAGS_${_cfg_uc}"
            "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${_cfg_uc}}")
    endforeach()
    get_directory_property(_cheetah_dir_copts COMPILE_OPTIONS)
    if(_cheetah_dir_copts)
        foreach(_copt IN LISTS _cheetah_dir_copts)
            _cheetah_check_assembler_flags("Directory COMPILE_OPTIONS" "${_copt}")
        endforeach()
        string(JOIN " " _cheetah_dir_copts_str ${_cheetah_dir_copts})
        _cheetah_check_assembler_flags("Directory COMPILE_OPTIONS" "${_cheetah_dir_copts_str}")
    endif()
endif()

if(MSVC)
    set(CHEETAH_WARN_FLAGS /W4 /wd4324)
    if(CHEETAH_WARNINGS_AS_ERRORS)
        list(APPEND CHEETAH_WARN_FLAGS /WX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND CHEETAH_WARN_FLAGS -Wno-error=unused-command-line-argument)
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
#     at the platform's baseline ISA (NO AVX/AVX2/GFNI/SSSE3/BMI/POPCNT/AES/PCLMUL/ADX/MOVBE).
#   - ONLY pure-POD, zero-STL-instantiation, zero-COMDAT leaf kernel .cpp files
#     receive per-file SIMD compiler flags.
# ----------------------------------------------------------------------------
set(CHEETAH_BASELINE_SOURCES
    src/cheetah_cpu.cpp
    src/cheetah.cpp
    src/cheetah_scrub.cpp
    src/internal/core/topology.cpp
    src/internal/regime2b/regime2b_tower_lch32.cpp
    src/internal/portable/portable_codecs.cpp
    src/internal/portable/kernels_scalar.cpp
    src/internal/shard_ec/shard_ec.cpp
    src/internal/shard_ec/parity_update.cpp
    src/internal/shard_ec/parity_update_cantor_gf16.cpp
)

set(CHEETAH_SIMD_LEAF_SOURCES "")
set(CHEETAH_GFNI_LEAF_SOURCES "")
set(CHEETAH_AVX512_GFNI_LEAF_SOURCES "")
set(CHEETAH_AVX512_PORTABLE_LEAF_SOURCES "")
set(CHEETAH_AVX2_LEAF_SOURCES "")
set(CHEETAH_SSSE3_LEAF_SOURCES "")
set(CHEETAH_AESNI_LEAF_SOURCES "")
set(CHEETAH_AVX512_VAES_LEAF_SOURCES "")
set(CHEETAH_NEON_AES_LEAF_SOURCES "")
set(CHEETAH_NEON_LEAF_SOURCES "")
set(CHEETAH_NEON_PMULL_LEAF_SOURCES "")
set(CHEETAH_NEON_SHA3_LEAF_SOURCES "")
set(CHEETAH_SVE2_LEAF_SOURCES "")
set(CHEETAH_WASM_SIMD128_LEAF_SOURCES "")
set(CHEETAH_ISA_DEFINES "")
set(CHEETAH_X86_BASELINE_FLAGS "")
set(CHEETAH_X86_BASELINE_TARGET_FLAGS "")
set(CHEETAH_X86_BASELINE_C_TARGET_FLAGS "")

set(_cheetah_has_avx512_portable_src FALSE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/portable/kernels_avx512.cpp")
    set(_cheetah_has_avx512_portable_src TRUE)
endif()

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
    set(_cheetah_avx512_gfni_candidates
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

    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Native MSVC x64 (cl.exe) has no /arch:SSE2 override; reject inherited elevated /arch:* switches.
        _cheetah_collect_flag_vars(_cheetah_msvc_flag_vars)
        get_directory_property(_cheetah_msvc_dir_copts COMPILE_OPTIONS)
        foreach(_fvar IN LISTS _cheetah_msvc_flag_vars)
            if(NOT "${${_fvar}}" STREQUAL "")
                _cheetah_tokenize_windows_flags("${${_fvar}}" _wtoks)
                foreach(_tok IN LISTS _wtoks)
                    string(TOLOWER "${_tok}" _tok_lc)
                    if(_tok_lc MATCHES "^[-/]arch:(.+)$" AND NOT CMAKE_MATCH_1 STREQUAL "sse2")
                        message(FATAL_ERROR
                            "${_fvar} contains '${_tok}', which conflicts with the strict "
                            "SSE2 baseline of Cheetah baseline/SSSE3 TUs under native MSVC x64; "
                            "remove the global /arch: switch (per-TU ISA flags are managed automatically)")
                    endif()
                endforeach()
            endif()
        endforeach()
        foreach(_copt IN LISTS _cheetah_msvc_dir_copts)
            _cheetah_tokenize_windows_flags("${_copt}" _wtoks)
            foreach(_tok IN LISTS _wtoks)
                string(TOLOWER "${_tok}" _tok_lc)
                if(_tok_lc MATCHES "^[-/]arch:(.+)$" AND NOT CMAKE_MATCH_1 STREQUAL "sse2")
                    message(FATAL_ERROR
                        "Directory COMPILE_OPTIONS contains '${_tok}', which conflicts with the strict "
                        "SSE2 baseline of Cheetah baseline/SSSE3 TUs under native MSVC x64")
                endif()
            endforeach()
        endforeach()

        # BUG-13: Intrinsic-level capability probes for native MSVC /arch:AVX512 (strictly F/BW/VL,
        # NOT AVX512VBMI!) and AVX-512+GFNI.
        set(_cheetah_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
        set(CMAKE_REQUIRED_FLAGS "/arch:AVX512")
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m512i a = _mm512_setzero_si512();
                __m512i b = _mm512_shuffle_epi8(a, a);
                __m512i c = _mm512_ternarylogic_epi64(a, b, a, 0x96);
                __m256i d = _mm256_maskz_shuffle_epi8(0xFFFFFFFFu,
                                                      _mm512_castsi512_si256(c),
                                                      _mm512_castsi512_si256(a));
                return _mm_cvtsi128_si32(_mm256_castsi256_si128(d));
            }
        " _cheetah_msvc_has_avx512)
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m512i a = _mm512_setzero_si512();
                __m512i b = _mm512_gf2p8mul_epi8(a, a);
                __m512i c = _mm512_gf2p8affine_epi64_epi8(b, a, 0);
                return _mm_cvtsi128_si32(_mm512_castsi512_si128(c));
            }
        " _cheetah_msvc_has_avx512_gfni)
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m512i a = _mm512_setzero_si512();
                __m512i b = _mm512_aesenc_epi128(a, a);
                return _mm_cvtsi128_si32(_mm512_castsi512_si128(b));
            }
        " _cheetah_msvc_has_avx512_vaes)
        set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_req_flags}")
        check_cxx_source_compiles("
            #include <emmintrin.h>
            #include <wmmintrin.h>
            int main() {
                __m128i a = _mm_setzero_si128();
                __m128i b = _mm_aesenc_si128(a, a);
                return _mm_cvtsi128_si32(b);
            }
        " _cheetah_msvc_has_aesni)

        if(_cheetah_msvc_has_avx512_gfni)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_AVX512_GFNI=1)
            set(CHEETAH_AVX512_GFNI_LEAF_SOURCES ${_cheetah_avx512_gfni_candidates})
            list(APPEND CHEETAH_BASELINE_SOURCES
                src/internal/regime1/regime1_gf256_lch_avx512.cpp
                src/internal/regime2b/regime2b_tower_lch_avx512.cpp
                src/internal/regime0/regime0_direct_avx512.cpp
            )
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_GFNI_LEAF_SOURCES})
            set_source_files_properties(${CHEETAH_AVX512_GFNI_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "/arch:AVX512"
                COMPILE_DEFINITIONS "CHEETAH_ENABLE_GFNI=1;CHEETAH_ENABLE_AVX512_GFNI=1;CHEETAH_ALLOW_AVX512_LEAF=1"
            )
        endif()

        if(_cheetah_has_avx512_portable_src AND _cheetah_msvc_has_avx512)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_AVX512_PORTABLE=1)
            set(CHEETAH_AVX512_PORTABLE_LEAF_SOURCES src/internal/portable/kernels_avx512.cpp)
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_PORTABLE_LEAF_SOURCES})
            set_source_files_properties(${CHEETAH_AVX512_PORTABLE_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "/arch:AVX512"
                COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
            )
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_aesni.cpp" AND _cheetah_msvc_has_aesni)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_X86_AESNI=1)
            set(CHEETAH_AESNI_LEAF_SOURCES src/internal/scrub/scrub_kernels_aesni.cpp)
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AESNI_LEAF_SOURCES})
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_vaes.cpp" AND _cheetah_msvc_has_avx512_vaes)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_X86_VAES=1)
            set(CHEETAH_AVX512_VAES_LEAF_SOURCES src/internal/scrub/scrub_kernels_vaes.cpp)
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_VAES_LEAF_SOURCES})
            set_source_files_properties(${CHEETAH_AVX512_VAES_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "/arch:AVX512"
                COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
            )
        endif()

        check_cxx_compiler_flag("/arch:SSE2" _cheetah_msvc_has_arch_sse2)
        if(_cheetah_msvc_has_arch_sse2)
            set_source_files_properties(${CHEETAH_BASELINE_SOURCES} ${CHEETAH_AESNI_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "/arch:SSE2"
            )
            set(CHEETAH_X86_BASELINE_TARGET_FLAGS "/arch:SSE2")
            set(CHEETAH_X86_BASELINE_C_TARGET_FLAGS "/arch:SSE2")
        endif()
        set_source_files_properties(${CHEETAH_GFNI_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
            COMPILE_DEFINITIONS "CHEETAH_ENABLE_GFNI=1"
        )
        set_source_files_properties(${CHEETAH_AVX2_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
        )
    else()
        # GCC, Clang, AppleClang, and Windows clang-cl (wrapped via /clang: in _cheetah_wrap_x86_flags_for):
        # Explicitly pin ALL orchestration TUs to strict baseline x86-64 (SSE2 only),
        # overriding any inherited -march=haswell / -march=native / -msse2avx / -msse4a.
        set(_cheetah_x86_baseline_common
            -march=x86-64
            -mtune=generic
            -mno-sse3
            -mno-ssse3
            -mno-sse4.1
            -mno-sse4.2
            -mno-sse4a
            -mno-pclmul
            -mno-vpclmulqdq
            -mno-aes
            -mno-vaes
            -mno-sha
            -mno-adx
            -mno-rdrnd
            -mno-rdseed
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
            -mno-movbe
            -mno-popcnt
            -mno-fma
            -mno-f16c
            -mno-cx16
            -mno-sahf
        )
        set(_cheetah_x86_baseline_cxx_raw ${_cheetah_x86_baseline_common})
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND _cheetah_x86_baseline_cxx_raw -mno-sse2avx)
        endif()
        set(_cheetah_x86_baseline_c_raw ${_cheetah_x86_baseline_common})
        if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
            list(APPEND _cheetah_x86_baseline_c_raw -mno-sse2avx)
        endif()
        _cheetah_wrap_x86_flags_for("${CMAKE_CXX_COMPILER_ID}" CHEETAH_X86_BASELINE_FLAGS ${_cheetah_x86_baseline_cxx_raw})
        _cheetah_wrap_x86_target_flags_for("${CMAKE_CXX_COMPILER_ID}" CHEETAH_X86_BASELINE_TARGET_FLAGS ${_cheetah_x86_baseline_cxx_raw})
        _cheetah_wrap_x86_target_flags_for("${CMAKE_C_COMPILER_ID}" CHEETAH_X86_BASELINE_C_TARGET_FLAGS ${_cheetah_x86_baseline_c_raw})
        set_source_files_properties(${CHEETAH_BASELINE_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_X86_BASELINE_FLAGS}"
        )

        # Optional ISA extensions never required by x86-64 SIMD leaf kernels.
        # Note: -mno-fma and -mno-f16c are deliberately OMITTED from AVX-512 leaf TUs
        # because Clang 20 disables __AVX512F__ when -mno-fma/-mno-f16c is passed.
        set(_cheetah_x86_simd_extra_neg
            -mno-sse4a
            -mno-pclmul
            -mno-vpclmulqdq
            -mno-aes
            -mno-vaes
            -mno-sha
            -mno-adx
            -mno-rdrnd
            -mno-rdseed
            -mno-movbe
            -mno-cx16
            -mno-lzcnt
        )

        # Helper formatting compiler-probe flag strings for single-arch, Apple universal, or clang-cl.
        function(_cheetah_format_x86_probe_flags out_var)
            _cheetah_wrap_x86_flags(_probe_list ${ARGN})
            string(JOIN " " _probe_str ${_probe_list})
            set(${out_var} "${_probe_str}" PARENT_SCOPE)
        endfunction()

        set(CHEETAH_TUNE_FLAG "")
        if(NOT MSVC)
            foreach(_tune znver5 znver4 znver3 generic)
                _cheetah_format_x86_probe_flags(_cheetah_tune_probe "-mtune=${_tune}")
                check_cxx_compiler_flag("${_cheetah_tune_probe}" _has_tune_${_tune})
                if(_has_tune_${_tune})
                    set(CHEETAH_TUNE_FLAG "-mtune=${_tune}")
                    break()
                endif()
            endforeach()
        endif()

        # x86-64 fallback for Clang < 20 (and pre-LLVM-20 AppleClang <= 17 / lacking znver5):
        # Clang 20+ achieves 0 ZMM spills natively with `-mtune=znver5`, whereas Clang < 20's `-mtune=znver4`
        # fallback requires `-fno-vectorize` on portable AVX-512 and `-fno-unroll-loops` on
        # Regime 2b / 2b32 / Shard-EC AVX-512 GFNI leaves to hold 0 ZMM spills across Linux, macOS, and Windows clang-cl.
        set(_cheetah_x86_pre_clang20 FALSE)
        if((CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "20.0")
            OR (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND (CMAKE_CXX_COMPILER_VERSION VERSION_LESS "18.0" OR NOT _has_tune_znver5))
        )
            set(_cheetah_x86_pre_clang20 TRUE)
        endif()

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
            -mno-fma
            -mno-f16c
            ${_cheetah_x86_simd_extra_neg}
        )
        if(CHEETAH_TUNE_FLAG)
            list(APPEND _cheetah_gfni_raw "${CHEETAH_TUNE_FLAG}")
        endif()
        _cheetah_wrap_x86_flags(CHEETAH_GFNI_FLAGS ${_cheetah_gfni_raw})
        if(NOT MSVC)
            list(APPEND CHEETAH_GFNI_FLAGS -fno-exceptions)
        endif()
        set_source_files_properties(${CHEETAH_GFNI_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_GFNI_FLAGS}"
        )

        # Isolated 512-bit AVX-512F/BW/VL + GFNI leaf TUs (32 ZMMs, VPTERNLOGD, 64B NT stores).
        # Keep -mno-fma and -mno-f16c OFF AVX-512 TUs so Clang 20 retains __AVX512F__.
        _cheetah_format_x86_probe_flags(_cheetah_avx512_gfni_probe -mavx512f -mavx512bw -mavx512vl -mgfni)
        check_cxx_compiler_flag("${_cheetah_avx512_gfni_probe}" _cheetah_has_avx512_gfni_flags)
        if(_cheetah_has_avx512_gfni_flags)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_AVX512_GFNI=1)
            set(CHEETAH_AVX512_GFNI_LEAF_SOURCES ${_cheetah_avx512_gfni_candidates})
            set(CHEETAH_AVX512_BASELINE_WRAPPERS
                src/internal/regime1/regime1_gf256_lch_avx512.cpp
                src/internal/regime2b/regime2b_tower_lch_avx512.cpp
                src/internal/regime0/regime0_direct_avx512.cpp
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
                ${_cheetah_x86_simd_extra_neg}
            )
            if(CHEETAH_TUNE_FLAG)
                list(APPEND _cheetah_avx512_gfni_raw "${CHEETAH_TUNE_FLAG}")
            endif()
            _cheetah_wrap_x86_flags(CHEETAH_AVX512_GFNI_FLAGS ${_cheetah_avx512_gfni_raw})
            if(NOT MSVC)
                list(APPEND CHEETAH_AVX512_GFNI_FLAGS -fno-exceptions)
            endif()
            set_source_files_properties(${CHEETAH_AVX512_GFNI_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "${CHEETAH_AVX512_GFNI_FLAGS}"
                COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
            )
            if(_cheetah_x86_pre_clang20)
                _cheetah_wrap_x86_flags(
                    _cheetah_avx512_gfni_no_unroll_flags
                    ${_cheetah_avx512_gfni_raw}
                    -fno-unroll-loops
                )
                if(NOT MSVC)
                    list(APPEND _cheetah_avx512_gfni_no_unroll_flags -fno-exceptions)
                endif()
                set_source_files_properties(
                    src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp
                    src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp
                    src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp
                    PROPERTIES
                    COMPILE_OPTIONS "${_cheetah_avx512_gfni_no_unroll_flags}"
                    COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
                )
            endif()
        endif()

        # Plain non-GFNI 512-bit AVX-512F/BW/VL portable leaf TU (XFER-05, guarded by EXISTS).
        # Keep -mno-fma and -mno-f16c OFF this TU so Clang 20 retains __AVX512F__.
        if(_cheetah_has_avx512_portable_src)
            _cheetah_format_x86_probe_flags(_cheetah_avx512_port_probe -mavx512f -mavx512bw -mavx512vl)
            check_cxx_compiler_flag("${_cheetah_avx512_port_probe}" _cheetah_has_avx512_portable_flags)
            if(_cheetah_has_avx512_portable_flags)
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_AVX512_PORTABLE=1)
                set(CHEETAH_AVX512_PORTABLE_LEAF_SOURCES src/internal/portable/kernels_avx512.cpp)
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_PORTABLE_LEAF_SOURCES})
                set(_cheetah_avx512_portable_raw
                    -march=x86-64
                    -mavx2
                    -mavx512f
                    -mavx512bw
                    -mavx512vl
                    -mno-gfni
                    -mno-bmi
                    -mno-bmi2
                    -mno-popcnt
                    -mno-avx512dq
                    -mno-avx512cd
                    -mno-avx512vbmi
                    -mno-avx512vbmi2
                    ${_cheetah_x86_simd_extra_neg}
                )
                _cheetah_format_x86_probe_flags(_cheetah_prefer_512_probe -mprefer-vector-width=512)
                check_cxx_compiler_flag("${_cheetah_prefer_512_probe}" _cheetah_has_prefer_vw512)
                if(_cheetah_has_prefer_vw512)
                    list(APPEND _cheetah_avx512_portable_raw -mprefer-vector-width=512)
                endif()
                if(CHEETAH_TUNE_FLAG)
                    list(APPEND _cheetah_avx512_portable_raw "${CHEETAH_TUNE_FLAG}")
                endif()
                if(_cheetah_x86_pre_clang20)
                    list(APPEND _cheetah_avx512_portable_raw -fno-vectorize)
                endif()
                _cheetah_wrap_x86_flags(CHEETAH_AVX512_PORTABLE_FLAGS ${_cheetah_avx512_portable_raw})
                if(NOT MSVC)
                    list(APPEND CHEETAH_AVX512_PORTABLE_FLAGS -fno-exceptions)
                endif()
                set_source_files_properties(${CHEETAH_AVX512_PORTABLE_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${CHEETAH_AVX512_PORTABLE_FLAGS}"
                    COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
                )
            endif()
        endif()

        # Pure AVX2 (NO GFNI, NO BMI/BMI2/POPCNT/LZCNT, NO FMA/F16C, NO AVX-512) for Haswell/Skylake/Zen 1-3.
        _cheetah_wrap_x86_flags(CHEETAH_AVX2_ONLY_FLAGS
            -march=x86-64
            -mavx2
            -mno-gfni
            -mno-bmi
            -mno-bmi2
            -mno-popcnt
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
            -mno-fma
            -mno-f16c
            ${_cheetah_x86_simd_extra_neg}
        )
        if(NOT MSVC)
            list(APPEND CHEETAH_AVX2_ONLY_FLAGS -fno-exceptions)
        endif()
        set_source_files_properties(${CHEETAH_AVX2_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_AVX2_ONLY_FLAGS}"
        )

        # Pure SSSE3 (NO SSE4/AVX/AVX2/AVX-512/GFNI/LZCNT/BMI/POPCNT/FMA/F16C) for Core 2 / Nehalem / Sandy Bridge.
        set(_cheetah_ssse3_raw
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
            -mno-bmi
            -mno-bmi2
            -mno-popcnt
            -mno-fma
            -mno-f16c
            ${_cheetah_x86_simd_extra_neg}
        )
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND _cheetah_ssse3_raw -mno-sse2avx)
        endif()
        _cheetah_wrap_x86_flags(CHEETAH_SSSE3_ONLY_FLAGS ${_cheetah_ssse3_raw})
        if(NOT MSVC)
            list(APPEND CHEETAH_SSSE3_ONLY_FLAGS -fno-exceptions)
        endif()
        set_source_files_properties(${CHEETAH_SSSE3_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${CHEETAH_SSSE3_ONLY_FLAGS}"
        )

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_aesni.cpp")
            _cheetah_format_x86_probe_flags(_cheetah_aesni_probe -msse2 -maes)
            check_cxx_compiler_flag("${_cheetah_aesni_probe}" _cheetah_has_aesni_flags)
            if(_cheetah_has_aesni_flags)
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_X86_AESNI=1)
                set(CHEETAH_AESNI_LEAF_SOURCES src/internal/scrub/scrub_kernels_aesni.cpp)
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AESNI_LEAF_SOURCES})
                set(_cheetah_aesni_raw
                    -march=x86-64
                    -msse2
                    -maes
                    -mno-sse3
                    -mno-ssse3
                    -mno-sse4.1
                    -mno-sse4.2
                    -mno-sse4a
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
                    -mno-pclmul
                    -mno-vpclmulqdq
                    -mno-vaes
                    -mno-sha
                    -mno-bmi
                    -mno-bmi2
                    -mno-popcnt
                    -mno-lzcnt
                    -mno-fma
                    -mno-f16c
                    -mno-adx
                    -mno-movbe
                    -mno-cx16
                    -mno-sahf
                )
                if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                    list(APPEND _cheetah_aesni_raw -mno-sse2avx)
                endif()
                _cheetah_wrap_x86_flags(CHEETAH_AESNI_ONLY_FLAGS ${_cheetah_aesni_raw})
                if(NOT MSVC)
                    list(APPEND CHEETAH_AESNI_ONLY_FLAGS -fno-exceptions)
                endif()
                set_source_files_properties(${CHEETAH_AESNI_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${CHEETAH_AESNI_ONLY_FLAGS}"
                )
            endif()
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_vaes.cpp")
            _cheetah_format_x86_probe_flags(_cheetah_vaes_probe -mavx512f -mavx512bw -mavx512vl -mvaes -maes)
            check_cxx_compiler_flag("${_cheetah_vaes_probe}" _cheetah_has_vaes_flags)
            if(_cheetah_has_vaes_flags)
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_X86_VAES=1)
                set(CHEETAH_AVX512_VAES_LEAF_SOURCES src/internal/scrub/scrub_kernels_vaes.cpp)
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_AVX512_VAES_LEAF_SOURCES})
                set(_cheetah_vaes_raw
                    -march=x86-64
                    -mavx2
                    -mavx512f
                    -mavx512bw
                    -mavx512vl
                    -mvaes
                    -maes
                    -mno-gfni
                    -mno-pclmul
                    -mno-vpclmulqdq
                    -mno-sha
                    -mno-bmi
                    -mno-bmi2
                    -mno-popcnt
                    -mno-lzcnt
                    -mno-avx512dq
                    -mno-avx512cd
                    -mno-avx512vbmi
                    -mno-avx512vbmi2
                    -mno-adx
                    -mno-movbe
                    -mno-cx16
                    -mno-sahf
                )
                if(CHEETAH_TUNE_FLAG)
                    list(APPEND _cheetah_vaes_raw "${CHEETAH_TUNE_FLAG}")
                endif()
                _cheetah_wrap_x86_flags(CHEETAH_AVX512_VAES_FLAGS ${_cheetah_vaes_raw})
                if(NOT MSVC)
                    list(APPEND CHEETAH_AVX512_VAES_FLAGS -fno-exceptions)
                endif()
                set_source_files_properties(${CHEETAH_AVX512_VAES_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${CHEETAH_AVX512_VAES_FLAGS}"
                    COMPILE_DEFINITIONS "CHEETAH_ALLOW_AVX512_LEAF=1"
                )
            endif()
        endif()
        # Keep AVX2, VEX AVX2+GFNI leaf kernels, and Regime 0 AVX-512 orchestration/kernel TUs
        # 64-byte aligned so unrelated TU edits cannot shift hot kernels across Zen 5 64B
        # cache/uOp-cache/BTB lines. Deliberately omit -falign-loops=64 (pads inner LUT loops)
        # and leave Regime 1/2b AVX-512 leaf TUs unpadded so compact Regime 2b L1I footprints
        # remain unchanged.
        if(NOT MSVC)
            check_cxx_compiler_flag("-falign-functions=64" _cheetah_has_align_fn64)
            if(_cheetah_has_align_fn64)
                set_property(SOURCE
                    src/internal/regime1/regime1_gf256_lch.cpp
                    ${CHEETAH_AVX2_LEAF_SOURCES}
                    ${CHEETAH_GFNI_LEAF_SOURCES}
                    APPEND PROPERTY COMPILE_OPTIONS -falign-functions=64
                )
                if(_cheetah_has_avx512_gfni_flags)
                    set_property(SOURCE
                        src/internal/regime0/regime0_direct_avx512.cpp
                        src/internal/regime0/regime0_kernels_avx512_gfni.cpp
                        src/internal/regime1/regime1_gf256_lch_avx512.cpp
                        APPEND PROPERTY COMPILE_OPTIONS -falign-functions=64
                    )
                endif()
                if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                    # Anchor cheetah_cpu.cpp (object #1 ahead of cheetah.cpp and topology.cpp) to a
                    # 128B boundary without trailing label/jump pad so cheetah_plan_decode /
                    # cheetah_plan_encode stay off Zen 5 64B/4K BTB alias boundaries when .cold changes.
                    set_property(SOURCE src/cheetah_cpu.cpp
                        APPEND PROPERTY COMPILE_OPTIONS
                        -falign-functions=128 -falign-labels=1 -falign-jumps=1
                    )
                endif()
            endif()
        endif()
    endif()
endif()

if(CHEETAH_ARCH_ARM64)
    list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_NEON=1 CHEETAH_BASELINE_ARMV80_ONLY=1)
    set(CHEETAH_NEON_LEAF_SOURCES src/internal/portable/kernels_neon.cpp)
    list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_LEAF_SOURCES})
    if((NOT MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "Clang") AND NOT CHEETAH_MACOS_UNIVERSAL)
        set(_cheetah_arm64_clang_cl FALSE)
        set(_cheetah_arm64_flag_pfx "")
        if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set(_cheetah_arm64_clang_cl TRUE)
            set(_cheetah_arm64_flag_pfx "/clang:")
        endif()
        set(_cheetah_arm64_base_flags "")
        if(APPLE)
            # Override BOTH AppleClang's implicit -mcpu=apple-m1 (ARMv8.5-A LSE/SHA3) AND any
            # externally inherited -march=armv8.x flag on Clang; on non-Clang compilers (e.g.
            # Homebrew GCC where combining -march= and -mcpu= triggers a -Werror conflict), fall
            # back to -mcpu=generic+... alone.
            if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                check_cxx_compiler_flag("-march=armv8-a+simd+nosve+nocrypto+nosha3+nolse -mcpu=generic+nosve+nocrypto+nosha3+nolse" _cheetah_has_apple_armv80_pair)
            endif()
            if(_cheetah_has_apple_armv80_pair)
                list(APPEND _cheetah_arm64_base_flags -march=armv8-a+simd+nosve+nocrypto+nosha3+nolse -mcpu=generic+nosve+nocrypto+nosha3+nolse)
            else()
                check_cxx_compiler_flag("-mcpu=generic+nosve+nocrypto+nosha3+nolse" _cheetah_has_mcpu_generic_strict)
                if(_cheetah_has_mcpu_generic_strict)
                    list(APPEND _cheetah_arm64_base_flags -mcpu=generic+nosve+nocrypto+nosha3+nolse)
                else()
                    check_cxx_compiler_flag("-mcpu=generic" _cheetah_has_mcpu_generic)
                    if(_cheetah_has_mcpu_generic)
                        list(APPEND _cheetah_arm64_base_flags -mcpu=generic)
                    endif()
                endif()
            endif()
        else()
            check_cxx_compiler_flag("${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+nosve+nocrypto+nosha3" _cheetah_has_armv80_strict)
            if(_cheetah_has_armv80_strict)
                list(APPEND _cheetah_arm64_base_flags "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+nosve+nocrypto+nosha3")
            else()
                check_cxx_compiler_flag("${_cheetah_arm64_flag_pfx}-march=armv8-a" _cheetah_has_armv8a)
                if(_cheetah_has_armv8a)
                    list(APPEND _cheetah_arm64_base_flags "${_cheetah_arm64_flag_pfx}-march=armv8-a")
                endif()
            endif()
            check_cxx_compiler_flag("${_cheetah_arm64_flag_pfx}-mtune=generic" _cheetah_has_mtune_generic)
            if(_cheetah_has_mtune_generic)
                list(APPEND _cheetah_arm64_base_flags "${_cheetah_arm64_flag_pfx}-mtune=generic")
            endif()
        endif()
        if(_cheetah_arm64_base_flags)
            set_source_files_properties(${CHEETAH_BASELINE_SOURCES} ${CHEETAH_NEON_LEAF_SOURCES} PROPERTIES
                COMPILE_OPTIONS "${_cheetah_arm64_base_flags}"
            )
            set(CHEETAH_X86_BASELINE_TARGET_FLAGS ${_cheetah_arm64_base_flags})
            set(CHEETAH_X86_BASELINE_C_TARGET_FLAGS ${_cheetah_arm64_base_flags})
        endif()
        if(NOT MSVC)
            set_property(SOURCE ${CHEETAH_NEON_LEAF_SOURCES} APPEND PROPERTY COMPILE_OPTIONS -fno-exceptions)
        endif()

        set(_cheetah_saved_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
        set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/portable/kernels_neon_pmull.cpp")
            set(_cheetah_arm64_pmull_flags "")
            set(_cheetah_pmull_src "
                #include <arm_neon.h>
                int main() { return static_cast<int>(vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(1u, 2u)), 0)); }
            ")
            set(_cheetah_saved_pm_flags "${CMAKE_REQUIRED_FLAGS}")
            if(APPLE)
                if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                    set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+simd+nosve+nosha3+nolse+crypto -mcpu=generic+nosve+nosha3+nolse+crypto")
                    check_cxx_source_compiles("${_cheetah_pmull_src}" _cheetah_has_apple_pmull_pair)
                endif()
                if(_cheetah_has_apple_pmull_pair)
                    list(APPEND _cheetah_arm64_pmull_flags -march=armv8-a+simd+nosve+nosha3+nolse+crypto -mcpu=generic+nosve+nosha3+nolse+crypto)
                else()
                    set(CMAKE_REQUIRED_FLAGS "-mcpu=generic+nosve+nosha3+nolse+crypto")
                    check_cxx_source_compiles("${_cheetah_pmull_src}" _cheetah_has_mcpu_generic_pmull)
                    if(_cheetah_has_mcpu_generic_pmull)
                        list(APPEND _cheetah_arm64_pmull_flags -mcpu=generic+nosve+nosha3+nolse+crypto)
                    endif()
                endif()
            else()
                set(CMAKE_REQUIRED_FLAGS "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+crypto+nosve+nosha3")
                check_cxx_source_compiles("${_cheetah_pmull_src}" _cheetah_has_arm64_pmull)
                if(_cheetah_has_arm64_pmull)
                    list(APPEND _cheetah_arm64_pmull_flags "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+crypto+nosve+nosha3")
                    if(_cheetah_has_mtune_generic)
                        list(APPEND _cheetah_arm64_pmull_flags "${_cheetah_arm64_flag_pfx}-mtune=generic")
                    endif()
                endif()
            endif()
            set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_pm_flags}")
            if(_cheetah_arm64_pmull_flags)
                if(NOT MSVC)
                    list(APPEND _cheetah_arm64_pmull_flags -fno-exceptions)
                endif()
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_PMULL=1 CHEETAH_HAS_NEON_PMULL=1)
                set(CHEETAH_NEON_PMULL_LEAF_SOURCES src/internal/portable/kernels_neon_pmull.cpp)
                set_source_files_properties(${CHEETAH_NEON_PMULL_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${_cheetah_arm64_pmull_flags}"
                )
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_PMULL_LEAF_SOURCES})
            endif()
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_arm64_aes.cpp")
            set(_cheetah_arm64_aes_flags "")
            set(_cheetah_arm64_aes_src "
                #include <arm_neon.h>
                int main() {
                    uint8x16_t z = vdupq_n_u8(0);
                    return static_cast<int>(vgetq_lane_u8(vaesmcq_u8(vaeseq_u8(z, z)), 0));
                }
            ")
            set(_cheetah_saved_aes_flags "${CMAKE_REQUIRED_FLAGS}")
            if(APPLE)
                if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                    set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+simd+nosve+nosha3+nolse+aes -mcpu=generic+nosve+nosha3+nolse+aes")
                    check_cxx_source_compiles("${_cheetah_arm64_aes_src}" _cheetah_has_apple_aes_pair)
                endif()
                if(_cheetah_has_apple_aes_pair)
                    list(APPEND _cheetah_arm64_aes_flags -march=armv8-a+simd+nosve+nosha3+nolse+aes -mcpu=generic+nosve+nosha3+nolse+aes)
                else()
                    set(CMAKE_REQUIRED_FLAGS "-mcpu=generic+nosve+nosha3+nolse+crypto")
                    check_cxx_source_compiles("${_cheetah_arm64_aes_src}" _cheetah_has_mcpu_generic_aes)
                    if(_cheetah_has_mcpu_generic_aes)
                        list(APPEND _cheetah_arm64_aes_flags -mcpu=generic+nosve+nosha3+nolse+crypto)
                    endif()
                endif()
            else()
                set(CMAKE_REQUIRED_FLAGS "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+aes+nosve+nosha3")
                check_cxx_source_compiles("${_cheetah_arm64_aes_src}" _cheetah_has_arm64_aes_only)
                if(_cheetah_has_arm64_aes_only)
                    list(APPEND _cheetah_arm64_aes_flags "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+aes+nosve+nosha3")
                else()
                    set(CMAKE_REQUIRED_FLAGS "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+crypto+nosve+nosha3")
                    check_cxx_source_compiles("${_cheetah_arm64_aes_src}" _cheetah_has_arm64_crypto_aes)
                    if(_cheetah_has_arm64_crypto_aes)
                        list(APPEND _cheetah_arm64_aes_flags "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+crypto+nosve+nosha3")
                    endif()
                endif()
                if(_cheetah_arm64_aes_flags AND _cheetah_has_mtune_generic)
                    list(APPEND _cheetah_arm64_aes_flags "${_cheetah_arm64_flag_pfx}-mtune=generic")
                endif()
            endif()
            set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_aes_flags}")
            if(_cheetah_arm64_aes_flags)
                if(NOT MSVC)
                    list(APPEND _cheetah_arm64_aes_flags -fno-exceptions)
                endif()
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_AES=1)
                set(CHEETAH_NEON_AES_LEAF_SOURCES src/internal/scrub/scrub_kernels_arm64_aes.cpp)
                set_source_files_properties(${CHEETAH_NEON_AES_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${_cheetah_arm64_aes_flags}"
                )
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_AES_LEAF_SOURCES})
            endif()
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/portable/kernels_neon_sha3.cpp")
            set(_cheetah_arm64_sha3_flags "")
            if(APPLE)
                # AppleClang requires +sha3 AFTER +nocrypto; GNU as requires +sha3 BEFORE +nosve.
                if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                    check_cxx_compiler_flag("-march=armv8-a+simd+nosve+nocrypto+sha3 -mcpu=generic+nosve+nocrypto+sha3" _cheetah_has_apple_sha3_pair)
                endif()
                if(_cheetah_has_apple_sha3_pair)
                    list(APPEND _cheetah_arm64_sha3_flags -march=armv8-a+simd+nosve+nocrypto+sha3 -mcpu=generic+nosve+nocrypto+sha3)
                else()
                    check_cxx_compiler_flag("-mcpu=generic+nosve+nocrypto+sha3" _cheetah_has_mcpu_generic_sha3)
                    if(_cheetah_has_mcpu_generic_sha3)
                        list(APPEND _cheetah_arm64_sha3_flags -mcpu=generic+nosve+nocrypto+sha3)
                    endif()
                endif()
            else()
                check_cxx_compiler_flag("${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+sha3+nosve" _cheetah_has_arm64_sha3)
                if(_cheetah_has_arm64_sha3)
                    list(APPEND _cheetah_arm64_sha3_flags "${_cheetah_arm64_flag_pfx}-march=armv8-a+simd+sha3+nosve")
                    if(_cheetah_has_mtune_generic)
                        list(APPEND _cheetah_arm64_sha3_flags "${_cheetah_arm64_flag_pfx}-mtune=generic")
                    endif()
                endif()
            endif()
            if(_cheetah_arm64_sha3_flags)
                if(NOT MSVC)
                    list(APPEND _cheetah_arm64_sha3_flags -fno-exceptions)
                endif()
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_SHA3=1 CHEETAH_HAS_NEON_SHA3=1)
                set(CHEETAH_NEON_SHA3_LEAF_SOURCES src/internal/portable/kernels_neon_sha3.cpp)
                set_source_files_properties(${CHEETAH_NEON_SHA3_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${_cheetah_arm64_sha3_flags}"
                )
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_SHA3_LEAF_SOURCES})
            endif()
        endif()

        if(NOT APPLE AND NOT MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/portable/kernels_sve2.cpp")
            check_cxx_compiler_flag("-march=armv8-a+sve2+sha3 -msve-vector-bits=scalable" _cheetah_has_arm64_sve_scalable)
            set(_cheetah_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
            if(_cheetah_has_arm64_sve_scalable)
                set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+sve2+sha3 -msve-vector-bits=scalable")
            else()
                set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+sve2+sha3")
            endif()
            check_cxx_source_compiles("
                #include <arm_sve.h>
                #if defined(__ARM_FEATURE_SVE_BITS) && (__ARM_FEATURE_SVE_BITS != 0)
                # error \"SVE2 leaf requires scalable VLA SVE (__ARM_FEATURE_SVE_BITS == 0)\"
                #endif
                int main() {
                    svuint8_t a = svdup_u8(1u), b = svdup_u8(2u), c = svdup_u8(4u);
                    svuint8_t r = sveor3_u8(a, b, c);
                    return static_cast<int>(svcntb()) + static_cast<int>(svlastb_u8(svptrue_b8(), r));
                }
            " _cheetah_has_arm64_sve2)
            set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_req_flags}")
            if(_cheetah_has_arm64_sve2)
                list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_SVE2=1)
                set(CHEETAH_SVE2_LEAF_SOURCES src/internal/portable/kernels_sve2.cpp)
                set(_cheetah_arm64_sve2_flags -march=armv8-a+sve2+sha3)
                option(CHEETAH_SVE2 "Alias for CHEETAH_SVE2_EXTRAS" OFF)
                option(CHEETAH_SVE2_EXTRAS "Use SVE2 two-table delta strips on Linux AArch64" OFF)
                if((CHEETAH_SVE2_EXTRAS OR CHEETAH_SVE2) AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
                    set(_cheetah_arm64_sve2_flags -march=armv8-a+sve2+sha3+sve2-aes+sve2-bitperm)
                    list(APPEND CHEETAH_ISA_DEFINES CHEETAH_SVE2_EXTRAS=1)
                endif()
                if(_cheetah_has_arm64_sve_scalable)
                    list(APPEND _cheetah_arm64_sve2_flags -msve-vector-bits=scalable)
                endif()
                if(_cheetah_has_mtune_generic)
                    list(APPEND _cheetah_arm64_sve2_flags -mtune=generic)
                endif()
                list(APPEND _cheetah_arm64_sve2_flags -fno-exceptions)
                set_source_files_properties(${CHEETAH_SVE2_LEAF_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${_cheetah_arm64_sve2_flags}"
                )
                list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_SVE2_LEAF_SOURCES})
            endif()
        endif()
        set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_cheetah_saved_try_type}")
    elseif(CHEETAH_MACOS_UNIVERSAL)
        # -Xarch_arm64 does not match arm64e. Apply the baseline to every
        # requested ARM slice and probe the optional SHA3 tier as a unit.
        set(_cheetah_arm_base_src "")
        set(_cheetah_arm_base_tgt "")
        set(_cheetah_arm_aes_src "")
        set(_cheetah_arm_pmull_src "")
        set(_cheetah_arm_sha3_src "")
        foreach(_arch IN LISTS _cheetah_osx_arm_arches)
            foreach(_flag IN ITEMS -march=armv8-a+simd -mcpu=generic)
                set(_base "${_flag}+nosve+nocrypto+nosha3+nolse")
                list(APPEND _cheetah_arm_base_src "-Xarch_${_arch}" "${_base}")
                list(APPEND _cheetah_arm_base_tgt "SHELL:-Xarch_${_arch} ${_base}")
                list(APPEND _cheetah_arm_aes_src "-Xarch_${_arch}" "${_flag}+nosve+nosha3+nolse+aes")
                list(APPEND _cheetah_arm_pmull_src "-Xarch_${_arch}" "${_flag}+nosve+nosha3+nolse+crypto")
                list(APPEND _cheetah_arm_sha3_src "-Xarch_${_arch}" "${_flag}+nosve+nocrypto+sha3+nolse")
            endforeach()
        endforeach()
        set_property(SOURCE ${CHEETAH_BASELINE_SOURCES} ${CHEETAH_NEON_LEAF_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS ${_cheetah_arm_base_src})
        list(APPEND CHEETAH_X86_BASELINE_TARGET_FLAGS ${_cheetah_arm_base_tgt})
        list(APPEND CHEETAH_X86_BASELINE_C_TARGET_FLAGS ${_cheetah_arm_base_tgt})
        set_property(SOURCE ${CHEETAH_NEON_LEAF_SOURCES} APPEND PROPERTY COMPILE_OPTIONS -fno-exceptions)
        string(JOIN " " _cheetah_pmull_probe ${_cheetah_arm_pmull_src})
        check_cxx_compiler_flag("${_cheetah_pmull_probe}" _cheetah_has_universal_pmull)
        if(_cheetah_has_universal_pmull AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/portable/kernels_neon_pmull.cpp")
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_PMULL=1 CHEETAH_HAS_NEON_PMULL=1)
            set(CHEETAH_NEON_PMULL_LEAF_SOURCES src/internal/portable/kernels_neon_pmull.cpp)
            set_property(SOURCE ${CHEETAH_NEON_PMULL_LEAF_SOURCES}
                APPEND PROPERTY COMPILE_OPTIONS ${_cheetah_arm_pmull_src} -fno-exceptions)
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_PMULL_LEAF_SOURCES})
        endif()
        string(JOIN " " _cheetah_aes_probe ${_cheetah_arm_aes_src})
        check_cxx_compiler_flag("${_cheetah_aes_probe}" _cheetah_has_universal_aes)
        if((_cheetah_has_universal_aes OR _cheetah_has_universal_pmull) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_arm64_aes.cpp")
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_AES=1)
            set(CHEETAH_NEON_AES_LEAF_SOURCES src/internal/scrub/scrub_kernels_arm64_aes.cpp)
            if(_cheetah_has_universal_aes)
                set_property(SOURCE ${CHEETAH_NEON_AES_LEAF_SOURCES}
                    APPEND PROPERTY COMPILE_OPTIONS ${_cheetah_arm_aes_src} -fno-exceptions)
            else()
                set_property(SOURCE ${CHEETAH_NEON_AES_LEAF_SOURCES}
                    APPEND PROPERTY COMPILE_OPTIONS ${_cheetah_arm_pmull_src} -fno-exceptions)
            endif()
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_AES_LEAF_SOURCES})
        endif()
        string(JOIN " " _cheetah_sha3_probe ${_cheetah_arm_sha3_src})
        check_cxx_compiler_flag("${_cheetah_sha3_probe}" _cheetah_has_universal_sha3)
        if(_cheetah_has_universal_sha3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/portable/kernels_neon_sha3.cpp")
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_SHA3=1 CHEETAH_HAS_NEON_SHA3=1)
            set(CHEETAH_NEON_SHA3_LEAF_SOURCES src/internal/portable/kernels_neon_sha3.cpp)
            set_property(SOURCE ${CHEETAH_NEON_SHA3_LEAF_SOURCES}
                APPEND PROPERTY COMPILE_OPTIONS ${_cheetah_arm_sha3_src} -fno-exceptions)
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_SHA3_LEAF_SOURCES})
        endif()
    elseif(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/scrub/scrub_kernels_arm64_aes.cpp")
        check_cxx_source_compiles("
            #include <arm64_neon.h>
            int main() {
                uint8x16_t z = vdupq_n_u8(0);
                return static_cast<int>(vgetq_lane_u8(vaesmcq_u8(vaeseq_u8(z, z)), 0));
            }
        " _cheetah_msvc_has_arm64_aes)
        if(_cheetah_msvc_has_arm64_aes)
            list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_ARM64_AES=1)
            set(CHEETAH_NEON_AES_LEAF_SOURCES src/internal/scrub/scrub_kernels_arm64_aes.cpp)
            list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_AES_LEAF_SOURCES})
        endif()
    endif()
elseif(CHEETAH_ARCH_ARM32)
    set(_cheetah_saved_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(_cheetah_arm32_neon_src "
        #include <arm_neon.h>
        int main() { return static_cast<int>(vgetq_lane_u8(vdupq_n_u8(0u), 0)); }
    ")
    set(_cheetah_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_req_flags} -mfpu=neon")
    check_cxx_source_compiles("${_cheetah_arm32_neon_src}" _cheetah_has_arm32_neon)
    set(_cheetah_arm32_neon_flags -mfpu=neon)
    if(NOT _cheetah_has_arm32_neon)
        set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_req_flags} -march=armv7-a -mfpu=neon")
        check_cxx_source_compiles("${_cheetah_arm32_neon_src}" _cheetah_has_arm32_neon_v7)
        set(_cheetah_arm32_neon_flags -march=armv7-a -mfpu=neon)
    endif()
    set(CMAKE_REQUIRED_FLAGS "${_cheetah_saved_req_flags}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_cheetah_saved_try_type}")
    if(_cheetah_has_arm32_neon OR _cheetah_has_arm32_neon_v7)
        list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_NEON=1)
        set(CHEETAH_NEON_LEAF_SOURCES src/internal/portable/kernels_neon.cpp)
        set_source_files_properties(${CHEETAH_NEON_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${_cheetah_arm32_neon_flags}"
        )
        list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_NEON_LEAF_SOURCES})
    endif()
elseif(CHEETAH_ARCH_WASM32)
    set_source_files_properties(${CHEETAH_BASELINE_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-mno-simd128;-mno-relaxed-simd;-ffunction-sections;-fdata-sections"
    )
    set(CHEETAH_X86_BASELINE_TARGET_FLAGS -mno-simd128 -mno-relaxed-simd)
    set(CHEETAH_X86_BASELINE_C_TARGET_FLAGS -mno-simd128 -mno-relaxed-simd)
    if(CHEETAH_ENABLE_WASM_SIMD128)
        list(APPEND CHEETAH_ISA_DEFINES CHEETAH_HAS_WASM_SIMD128=1)
        set(CHEETAH_WASM_SIMD128_LEAF_SOURCES src/internal/portable/kernels_wasm_simd128.cpp)
        if(CHEETAH_WASM_RELAXED_SIMD)
            set(_ch_wasm_leaf_opts "-msimd128;-mrelaxed-simd;-DCHEETAH_WASM_RELAXED_SIMD=1;-fno-exceptions;-ffunction-sections;-fdata-sections")
        else()
            set(_ch_wasm_leaf_opts "-msimd128;-mno-relaxed-simd;-fno-exceptions;-ffunction-sections;-fdata-sections")
        endif()
        set_source_files_properties(${CHEETAH_WASM_SIMD128_LEAF_SOURCES} PROPERTIES
            COMPILE_OPTIONS "${_ch_wasm_leaf_opts}"
        )
        list(APPEND CHEETAH_SIMD_LEAF_SOURCES ${CHEETAH_WASM_SIMD128_LEAF_SOURCES})
    endif()
endif()

# Emit build-configured ISA tier manifest for automated ELF auditing (BUG-30 / tests/audit_isa.py).
function(_cheetah_json_string_array out_var)
    set(_items "")
    foreach(_p IN LISTS ARGN)
        list(APPEND _items "\"${_p}\"")
    endforeach()
    string(JOIN ", " _joined ${_items})
    set(${out_var} "[${_joined}]" PARENT_SCOPE)
endfunction()
_cheetah_json_string_array(_ch_man_base ${CHEETAH_BASELINE_SOURCES})
_cheetah_json_string_array(_ch_man_ssse3 ${CHEETAH_SSSE3_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_aesni ${CHEETAH_AESNI_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_avx512_vaes ${CHEETAH_AVX512_VAES_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_neon_aes ${CHEETAH_NEON_AES_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_avx2 ${CHEETAH_AVX2_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_gfni ${CHEETAH_GFNI_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_avx512 ${CHEETAH_AVX512_PORTABLE_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_avx512_gfni ${CHEETAH_AVX512_GFNI_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_neon ${CHEETAH_NEON_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_neon_pmull ${CHEETAH_NEON_PMULL_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_neon_sha3 ${CHEETAH_NEON_SHA3_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_sve2 ${CHEETAH_SVE2_LEAF_SOURCES})
_cheetah_json_string_array(_ch_man_wasm_simd128 ${CHEETAH_WASM_SIMD128_LEAF_SOURCES})
set(_ch_man_arch "scalar")
if(CHEETAH_MACOS_UNIVERSAL)
    set(_ch_man_arch "macos_universal")
elseif(CHEETAH_ARCH_X86_64)
    set(_ch_man_arch "x86_64")
elseif(CHEETAH_ARCH_ARM64)
    set(_ch_man_arch "arm64")
elseif(CHEETAH_ARCH_ARM32)
    set(_ch_man_arch "arm32")
elseif(CHEETAH_ARCH_WASM32)
    set(_ch_man_arch "wasm32")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cheetah_isa_manifest.json" "{\n  \"arch\": \"${_ch_man_arch}\",\n  \"tiers\": {\n    \"baseline\": ${_ch_man_base},\n    \"ssse3\": ${_ch_man_ssse3},\n    \"aesni\": ${_ch_man_aesni},\n    \"avx512_vaes\": ${_ch_man_avx512_vaes},\n    \"avx2\": ${_ch_man_avx2},\n    \"avx2_gfni\": ${_ch_man_gfni},\n    \"avx512\": ${_ch_man_avx512},\n    \"avx512_gfni\": ${_ch_man_avx512_gfni},\n    \"neon\": ${_ch_man_neon},\n    \"neon_pmull\": ${_ch_man_neon_pmull},\n    \"neon_aes\": ${_ch_man_neon_aes},\n    \"neon_sha3\": ${_ch_man_neon_sha3},\n    \"sve2\": ${_ch_man_sve2},\n    \"wasm_simd128\": ${_ch_man_wasm_simd128}\n  }\n}\n")

# ----------------------------------------------------------------------------
# Deterministic Multi-ISA -fno-lto PGO Configuration (RECONCILED_SPEC.md §5.2)
#   - Zero extra flags when CHEETAH_PGO_MODE=OFF (strict zero-impact default).
#   - Compiler-specific flags (GCC 13 .gcda vs Clang 20 .profraw/.profdata,
#     zero GCC-only flags on Clang), strict -fno-lto per-TU ISA isolation,
#     and optional per-TU exclusion of AVX-512 ZMM leaf TUs.
# ----------------------------------------------------------------------------
string(TOUPPER "${CHEETAH_PGO_MODE}" _cheetah_pgo_mode)
if(_cheetah_pgo_mode STREQUAL "GEN")
    set(_cheetah_pgo_mode "GENERATE")
endif()
if(NOT _cheetah_pgo_mode MATCHES "^(OFF|GENERATE|USE)$")
    message(FATAL_ERROR
        "Invalid CHEETAH_PGO_MODE='${CHEETAH_PGO_MODE}'; expected OFF, GENERATE (or GEN), or USE")
endif()

set(_cheetah_pgo_active FALSE)
set(_cheetah_pgo_is_gcc FALSE)
set(_cheetah_pgo_is_clang FALSE)
set(_cheetah_pgo_dir "")
set(_cheetah_pgo_profile "")
set(_cheetah_pgo_link_private_flags "")
set(_cheetah_pgo_runtime_link_flags "")
set(_cheetah_pgo_gcda_files "")
if(NOT _cheetah_pgo_mode STREQUAL "OFF")
    get_property(_cheetah_is_multiconfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_cheetah_is_multiconfig)
        message(FATAL_ERROR
            "CHEETAH_PGO_MODE=${_cheetah_pgo_mode} requires a single-config generator (e.g. Ninja or Unix Makefiles); "
            "multi-config generators share one CHEETAH_PGO_DIR across configs and collide profile data")
    endif()

    if(MSVC)
        message(FATAL_ERROR
            "CHEETAH_PGO_MODE=${_cheetah_pgo_mode} is supported only with GCC or Clang (not MSVC/clang-cl)")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(_cheetah_pgo_is_gcc TRUE)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        set(_cheetah_pgo_is_clang TRUE)
    else()
        message(FATAL_ERROR
            "CHEETAH_PGO_MODE=${_cheetah_pgo_mode} requires GCC or Clang (got CMAKE_CXX_COMPILER_ID='${CMAKE_CXX_COMPILER_ID}')")
    endif()

    if(NOT "${CHEETAH_PGO_DIR}" STREQUAL "")
        set(_cheetah_pgo_dir "${CHEETAH_PGO_DIR}")
        cmake_path(ABSOLUTE_PATH _cheetah_pgo_dir BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
    endif()

    if(_cheetah_pgo_mode STREQUAL "GENERATE")
        if("${_cheetah_pgo_dir}" STREQUAL "")
            message(FATAL_ERROR
                "CHEETAH_PGO_MODE=GENERATE requires -DCHEETAH_PGO_DIR=<path>")
        endif()
        file(MAKE_DIRECTORY "${_cheetah_pgo_dir}")
    elseif(_cheetah_pgo_mode STREQUAL "USE")
        if(_cheetah_pgo_is_gcc)
            if("${_cheetah_pgo_dir}" STREQUAL "" OR NOT IS_DIRECTORY "${_cheetah_pgo_dir}")
                message(FATAL_ERROR
                    "CHEETAH_PGO_MODE=USE (GCC) requires an existing -DCHEETAH_PGO_DIR=<dir> containing .gcda files (got '${_cheetah_pgo_dir}')")
            endif()
            file(GLOB_RECURSE _cheetah_pgo_gcda_files CONFIGURE_DEPENDS "${_cheetah_pgo_dir}/*.gcda")
            if(NOT _cheetah_pgo_gcda_files)
                message(FATAL_ERROR
                    "CHEETAH_PGO_MODE=USE (GCC): no .gcda profile files found in '${_cheetah_pgo_dir}'. "
                    "Run pgo_train_cheetah from a CHEETAH_PGO_MODE=GENERATE build first.")
            endif()
        elseif(_cheetah_pgo_is_clang)
            if(NOT "${CHEETAH_PGO_PROFILE}" STREQUAL "")
                set(_cheetah_pgo_profile "${CHEETAH_PGO_PROFILE}")
                cmake_path(ABSOLUTE_PATH _cheetah_pgo_profile BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
            elseif(NOT "${_cheetah_pgo_dir}" STREQUAL "")
                set(_cheetah_pgo_profile "${_cheetah_pgo_dir}/merged.profdata")
            else()
                message(FATAL_ERROR
                    "CHEETAH_PGO_MODE=USE (Clang) requires -DCHEETAH_PGO_DIR=<dir> (with merged.profdata) or -DCHEETAH_PGO_PROFILE=<file.profdata>")
            endif()
            if(NOT EXISTS "${_cheetah_pgo_profile}" OR IS_DIRECTORY "${_cheetah_pgo_profile}")
                message(FATAL_ERROR
                    "CHEETAH_PGO_MODE=USE (Clang): profile file not found: '${_cheetah_pgo_profile}'. "
                    "Merge raw profiles first with: llvm-profdata-20 merge -output=\"${_cheetah_pgo_profile}\" \"${_cheetah_pgo_dir}\"/*.profraw")
            endif()
        endif()
    endif()

    set(_cheetah_pgo_sources
        ${CHEETAH_BASELINE_SOURCES}
        ${CHEETAH_SIMD_LEAF_SOURCES}
    )
    if(CHEETAH_PGO_EXCLUDE_ZMM_LEAVES)
        if(CHEETAH_AVX512_GFNI_LEAF_SOURCES)
            list(REMOVE_ITEM _cheetah_pgo_sources ${CHEETAH_AVX512_GFNI_LEAF_SOURCES})
        endif()
        if(CHEETAH_AVX512_PORTABLE_LEAF_SOURCES)
            list(REMOVE_ITEM _cheetah_pgo_sources ${CHEETAH_AVX512_PORTABLE_LEAF_SOURCES})
        endif()
        if(CHEETAH_AVX512_VAES_LEAF_SOURCES)
            list(REMOVE_ITEM _cheetah_pgo_sources ${CHEETAH_AVX512_VAES_LEAF_SOURCES})
        endif()
    endif()

    set(_cheetah_pgo_src_flags "")
    if(_cheetah_pgo_is_gcc)
        if(_cheetah_pgo_mode STREQUAL "GENERATE")
            set(_cheetah_pgo_src_flags
                "-fprofile-generate=${_cheetah_pgo_dir}"
                "-fprofile-update=atomic"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
            )
            set(_cheetah_pgo_runtime_link_flags "-fprofile-generate=${_cheetah_pgo_dir}")
            set(_cheetah_pgo_link_private_flags "-fno-lto" "${_cheetah_pgo_runtime_link_flags}")
        else()
            set(_cheetah_pgo_src_flags
                "-fprofile-use=${_cheetah_pgo_dir}"
                "-fprofile-correction"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
                "-Werror=missing-profile"
                "-Werror=coverage-mismatch"
            )
            set(_cheetah_pgo_link_private_flags "-fno-lto")
        endif()
    elseif(_cheetah_pgo_is_clang)
        if(_cheetah_pgo_mode STREQUAL "GENERATE")
            set(_cheetah_pgo_src_flags
                "-fprofile-instr-generate=${_cheetah_pgo_dir}/%p_%m.profraw"
                "-fprofile-update=atomic"
            )
            set(_cheetah_pgo_runtime_link_flags "-fprofile-instr-generate")
            set(_cheetah_pgo_link_private_flags "-fno-lto" "${_cheetah_pgo_runtime_link_flags}")
        else()
            set(_cheetah_pgo_src_flags
                "-fprofile-instr-use=${_cheetah_pgo_profile}"
                "-Werror=profile-instr-out-of-date"
            )
            set(_cheetah_pgo_link_private_flags "-fno-lto")
        endif()
    endif()

    if(_cheetah_pgo_is_gcc)
        # Canonicalize GCC's aux_base_name via -dumpbase <rel_src> so internal-linkage
        # (static / anonymous-namespace) gcov function IDs match 1:1 across cheetah,
        # cheetah_internal_static, static/shared builds, and distinct GEN/USE build dirs.
        foreach(_pgo_src IN LISTS _cheetah_pgo_sources)
            set_property(SOURCE "${_pgo_src}" APPEND PROPERTY
                COMPILE_OPTIONS ${_cheetah_pgo_src_flags} "-dumpbase" "${_pgo_src}"
            )
            if(_cheetah_pgo_mode STREQUAL "USE")
                string(REPLACE "/" "#" _cheetah_gcda_rel "${_pgo_src}")
                set(_cheetah_gcda_file "${_cheetah_pgo_dir}/${_cheetah_gcda_rel}.gcda")
                if(NOT EXISTS "${_cheetah_gcda_file}")
                    message(FATAL_ERROR
                        "CHEETAH_PGO_MODE=USE (GCC): missing required profile '${_cheetah_gcda_file}' for '${_pgo_src}'. "
                        "Run pgo_train_cheetah from a CHEETAH_PGO_MODE=GENERATE build first.")
                endif()
                set_property(SOURCE "${_pgo_src}" APPEND PROPERTY
                    OBJECT_DEPENDS "${_cheetah_gcda_file}"
                )
            endif()
        endforeach()
    else()
        set_property(SOURCE ${_cheetah_pgo_sources} APPEND PROPERTY
            COMPILE_OPTIONS ${_cheetah_pgo_src_flags}
        )
        if(_cheetah_pgo_mode STREQUAL "USE")
            set_property(SOURCE ${_cheetah_pgo_sources} APPEND PROPERTY
                OBJECT_DEPENDS "${_cheetah_pgo_profile}"
            )
        endif()
    endif()
    set(_cheetah_pgo_active TRUE)
    if(_cheetah_pgo_is_gcc)
        message(STATUS "Cheetah PGO: mode=${_cheetah_pgo_mode} compiler=GNU dir=${_cheetah_pgo_dir} exclude_zmm=${CHEETAH_PGO_EXCLUDE_ZMM_LEAVES}")
    else()
        if(_cheetah_pgo_mode STREQUAL "GENERATE")
            message(STATUS "Cheetah PGO: mode=GENERATE compiler=Clang dir=${_cheetah_pgo_dir} exclude_zmm=${CHEETAH_PGO_EXCLUDE_ZMM_LEAVES}")
        else()
            message(STATUS "Cheetah PGO: mode=USE compiler=Clang profile=${_cheetah_pgo_profile} exclude_zmm=${CHEETAH_PGO_EXCLUDE_ZMM_LEAVES}")
        endif()
    endif()
endif()

# ----------------------------------------------------------------------------
# Exact Public C ABI Symbol Allowlist (30 CHEETAH_EXPORT functions: 27 CHEETAH_2.0 + 3 CHEETAH_2.1)
# ----------------------------------------------------------------------------
set(_cheetah_exported_symbols
    cheetah_detected_isa
    cheetah_options_default
    cheetah_result_string
    cheetah_engine_name
    cheetah_isa_name
    cheetah_alignment
    cheetah_alloc_aligned
    cheetah_free_aligned
    cheetah_thread_pool_create
    cheetah_thread_pool_destroy
    cheetah_thread_pool_num_threads
    cheetah_plan_create
    cheetah_plan_destroy
    cheetah_plan_engine
    cheetah_plan_isa
    cheetah_plan_engine_detail
    cheetah_plan_original_count
    cheetah_plan_recovery_count
    cheetah_plan_num_threads
    cheetah_plan_granularity
    cheetah_plan_scratch_bytes
    cheetah_plan_encode
    cheetah_plan_recover
    cheetah_plan_verify
    cheetah_plan_locate
    cheetah_plan_correct
    cheetah_plan_update_parity
    cheetah_plan_scrub_scratch_bytes
    cheetah_plan_witness_generate
    cheetah_plan_scrub_extents
)

# Configure-time parity check against include/cheetah.h (BUG-28).
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/cheetah.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/cheetah/scrub.h"
)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/cheetah.h" _cheetah_hdr_text)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/cheetah/scrub.h" _cheetah_scrub_hdr_text)
string(APPEND _cheetah_hdr_text "\n${_cheetah_scrub_hdr_text}")
string(ASCII 30 _ch_rs)
string(ASCII 31 _ch_us)
string(REPLACE "*/" "${_ch_us}" _cheetah_hdr_clean "${_cheetah_hdr_text}")
string(REGEX REPLACE "/\\*[^${_ch_us}]*${_ch_us}" " " _cheetah_hdr_clean "${_cheetah_hdr_clean}")
string(REGEX REPLACE "//[^\r\n]*" "" _cheetah_hdr_clean "${_cheetah_hdr_clean}")
string(REGEX REPLACE "(^|\n)[ \t]*#[^\n]*" "\n" _cheetah_hdr_clean "${_cheetah_hdr_clean}")
string(REPLACE ";" "${_ch_rs}" _cheetah_hdr_nosemi "${_cheetah_hdr_clean}")
string(REGEX MATCHALL "CHEETAH_EXPORT[^${_ch_rs}]*${_ch_rs}" _cheetah_hdr_decls "${_cheetah_hdr_nosemi}")
set(_cheetah_hdr_symbols "")
foreach(_decl IN LISTS _cheetah_hdr_decls)
    if(_decl MATCHES "^CHEETAH_EXPORT[ \t\r\n]+[A-Za-z0-9_* \t\r\n]+[ \t\r\n*](cheetah_[A-Za-z0-9_]+)[ \t\r\n]*\\([^()]*\\)[ \t\r\n]*${_ch_rs}$")
        list(APPEND _cheetah_hdr_symbols "${CMAKE_MATCH_1}")
    else()
        string(REPLACE "${_ch_rs}" ";" _decl_pretty "${_decl}")
        message(FATAL_ERROR "Unrecognized CHEETAH_EXPORT declaration in include/cheetah.h:\n${_decl_pretty}")
    endif()
endforeach()
set(_cheetah_hdr_sorted ${_cheetah_hdr_symbols})
set(_cheetah_man_sorted ${_cheetah_exported_symbols})
list(SORT _cheetah_hdr_sorted)
list(SORT _cheetah_man_sorted)
if(NOT "${_cheetah_hdr_sorted}" STREQUAL "${_cheetah_man_sorted}")
    list(LENGTH _cheetah_hdr_sorted _hdr_cnt)
    list(LENGTH _cheetah_man_sorted _man_cnt)
    message(FATAL_ERROR
        "include/cheetah.h CHEETAH_EXPORT declarations (${_hdr_cnt}) do not match "
        "_cheetah_exported_symbols manifest (${_man_cnt})")
endif()

# Align every ELF we ship, including the CLI when linked statically.
# Keep this directory-local so installed targets impose no flags on clients.
if(ANDROID)
    add_link_options("-Wl,-z,max-page-size=16384")
    if(CHEETAH_ARCH_ARM64)
        # Outlined atomics pull compiler-rt's LSE helpers and CPU feature
        # constructor into baseline ELFs even with -march=armv8-a.
        check_cxx_compiler_flag("-mno-outline-atomics" _cheetah_has_no_outline_atomics)
        if(_cheetah_has_no_outline_atomics)
            add_compile_options(-mno-outline-atomics)
        endif()
    endif()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(CHEETAH_ARCH_ARM64)
        # AArch64 Linux can boot with 4, 16 or 64 KiB pages.
        add_link_options("-Wl,-z,max-page-size=65536")
    elseif(CHEETAH_ANDROID_16K_PAGES)
        add_link_options("-Wl,-z,max-page-size=16384")
    endif()
endif()

add_library(cheetah
    ${CHEETAH_BASELINE_SOURCES}
    ${CHEETAH_SIMD_LEAF_SOURCES}
)
add_library(cheetah::cheetah ALIAS cheetah)

target_compile_definitions(cheetah PRIVATE ${CHEETAH_ISA_DEFINES})
if(CHEETAH_ENABLE_POOL_DIAG)
    target_compile_definitions(cheetah PRIVATE CHEETAH_ENABLE_POOL_DIAG=1)
endif()
if(BUILD_SHARED_LIBS AND (WIN32 OR CYGWIN))
    target_compile_definitions(cheetah
        PRIVATE CHEETAH_BUILDING_DLL
        INTERFACE CHEETAH_USING_DLL
    )
endif()
# BUG-14: Never export unconditional cxx_std_20 onto pure-C consumers (`project(client LANGUAGES C)`).
# Guard with $<BOOL:$<CXX_COMPILER_ID>> (valid in INTERFACE_COMPILE_FEATURES; evaluates to 0 when
# CXX is not enabled and to cxx_std_20 for CXX consumers without downgrading C++23+).
target_compile_features(cheetah
    PRIVATE cxx_std_20
    INTERFACE "$<$<BOOL:$<CXX_COMPILER_ID>>:cxx_std_20>"
)
# BUG-28: Disable IPO across both generic and per-config properties so parent
# `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION_<CONFIG>=ON` cannot defeat per-TU ISA isolation.
function(_cheetah_disable_ipo_all_configs target_name)
    set(_ipo_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        if(NOT "${_cfg}" STREQUAL "")
            string(TOUPPER "${_cfg}" _cfg_uc)
            list(APPEND _ipo_cfgs "${_cfg_uc}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _ipo_cfgs)
    set_target_properties(${target_name} PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
    foreach(_cfg_uc IN LISTS _ipo_cfgs)
        set_target_properties(${target_name} PROPERTIES "INTERPROCEDURAL_OPTIMIZATION_${_cfg_uc}" FALSE)
    endforeach()
endfunction()

# BUG-28: Hidden visibility, shared library SONAME/versioning, and strict per-TU isolation
# (disable inherited CMAKE_UNITY_BUILD and CMAKE_INTERPROCEDURAL_OPTIMIZATION[_<CONFIG>]).
set_target_properties(cheetah PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    UNITY_BUILD OFF
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}"
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
)
_cheetah_disable_ipo_all_configs(cheetah)

if(BUILD_SHARED_LIBS)
    if(APPLE)
        list(JOIN _cheetah_exported_symbols "\n_" _cheetah_exp_content)
        set(_cheetah_exp_file "${CMAKE_CURRENT_BINARY_DIR}/cheetah_exports.exp")
        file(CONFIGURE
            OUTPUT "${_cheetah_exp_file}"
            CONTENT "_@_cheetah_exp_content@"
            @ONLY
            NEWLINE_STYLE LF
        )
        target_link_options(cheetah PRIVATE
            "SHELL:-Xlinker -exported_symbols_list -Xlinker \"${_cheetah_exp_file}\""
        )
        set_property(TARGET cheetah APPEND PROPERTY LINK_DEPENDS "${_cheetah_exp_file}")
    elseif(UNIX)
        set(_cheetah_ver_file "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cheetah.map")
        target_link_options(cheetah PRIVATE
            "SHELL:-Xlinker --version-script=\"${_cheetah_ver_file}\""
            "-Wl,--exclude-libs,ALL"
        )
        set_property(TARGET cheetah APPEND PROPERTY LINK_DEPENDS "${_cheetah_ver_file}")
    elseif(MINGW)
        target_link_options(cheetah PRIVATE "-Wl,--exclude-libs,ALL")
    endif()
endif()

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
            /EHs-c-
            /D_HAS_EXCEPTIONS=0
            /GR-
            $<$<CXX_COMPILER_ID:MSVC>:/GL->
            $<$<CXX_COMPILER_ID:Clang>:-fno-lto>
            $<$<CONFIG:Release>:/O2>
            $<$<CONFIG:RelWithDebInfo>:/O2>
    )
    if(BUILD_SHARED_LIBS)
        target_link_options(cheetah PRIVATE /LTCG:OFF)
    endif()
else()
    set(_cheetah_no_rtti_flags -fno-rtti)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND "${CMAKE_CXX_FLAGS}" MATCHES "fsanitize=[^ ]*(undefined|vptr)")
        list(APPEND _cheetah_no_rtti_flags -fno-sanitize=vptr)
    endif()
    target_compile_options(cheetah
        PRIVATE
            ${CHEETAH_WARN_FLAGS}
            -fno-exceptions
            ${_cheetah_no_rtti_flags}
            -fno-lto
            $<$<CONFIG:Release>:-O3>
            $<$<CONFIG:RelWithDebInfo>:-O3>
    )
endif()

if(_cheetah_pgo_active)
    target_compile_options(cheetah PRIVATE -fno-lto)
    target_link_options(cheetah PRIVATE ${_cheetah_pgo_link_private_flags})
    if(NOT BUILD_SHARED_LIBS AND _cheetah_pgo_mode STREQUAL "GENERATE")
        # Export only the profile runtime link flag (never -fno-lto) scoped to BUILD_INTERFACE
        # so downstream LTO executables link cleanly and install exports never capture build paths.
        target_link_options(cheetah INTERFACE "$<BUILD_INTERFACE:${_cheetah_pgo_runtime_link_flags}>")
    endif()
endif()

if(TARGET Threads::Threads)
    target_link_libraries(cheetah PUBLIC Threads::Threads)
endif()

# 32-bit toolchains (ARMv6/ARMv7, MIPS32, RISC-V32) may lower 64-bit atomics to libatomic calls.
# Do NOT preset `_cheetah_atomic64_native` before `check_cxx_source_compiles` (which skips the probe
# whenever the variable is already defined in normal or cache scope!).
if(NOT MSVC AND NOT CHEETAH_ARCH_WASM32)
    check_cxx_source_compiles("
        #include <atomic>
        #include <cstdint>
        std::atomic<std::uint64_t> v{0};
        int main() {
            std::uint64_t e = v.load();
            v.compare_exchange_strong(e, e + 1u);
            return static_cast<int>(v.fetch_add(1u));
        }
    " _cheetah_atomic64_native)
    if(NOT _cheetah_atomic64_native)
        target_link_libraries(cheetah PUBLIC atomic)
    endif()
else()
    set(_cheetah_atomic64_native TRUE)
endif()

# BUG-14: Supply per-item C++ runtime link dependencies to pure-C CMake consumers linking
# the static archive (`NOT BUILD_SHARED_LIBS`) without polluting C++ link lines.
if(NOT BUILD_SHARED_LIBS AND NOT MSVC)
    set(_cheetah_c_runtime_libs "")
    set(_cheetah_c_has_cxx_rt FALSE)
    foreach(_imp_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
        if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+|m|atomic)$")
            list(APPEND _cheetah_c_runtime_libs "${_imp_lib}")
            if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+)$")
                set(_cheetah_c_has_cxx_rt TRUE)
            endif()
        endif()
    endforeach()
    if(NOT _cheetah_c_has_cxx_rt)
        if(APPLE OR ANDROID)
            list(APPEND _cheetah_c_runtime_libs "c++")
        elseif(UNIX OR MINGW)
            list(APPEND _cheetah_c_runtime_libs "stdc++")
        endif()
    endif()
    if((UNIX AND NOT APPLE) OR MINGW)
        list(APPEND _cheetah_c_runtime_libs "m")
    endif()
    list(REMOVE_DUPLICATES _cheetah_c_runtime_libs)
    foreach(_rt_lib IN LISTS _cheetah_c_runtime_libs)
        target_link_libraries(cheetah INTERFACE "$<$<LINK_LANGUAGE:C>:${_rt_lib}>")
    endforeach()
endif()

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
    if(ANDROID)
        # The NDK links its unwinder statically for exception-enabled clients.
        target_compile_options(cheetah_cli PRIVATE -fno-exceptions -fno-rtti)
    endif()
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

set(_cheetah_want_pgo_train FALSE)
if((CHEETAH_BUILD_PGO_TRAIN OR _cheetah_pgo_mode STREQUAL "GENERATE") AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/pgo_train_cheetah.cpp")
    set(_cheetah_want_pgo_train TRUE)
endif()

# Whitebox internal static library (shared across internal unit tests, bench_ab, and
# opt-in/GENERATE pgo_train_cheetah). When PGO is OFF and CHEETAH_BUILD_PGO_TRAIN=OFF,
# this target is created strictly under CHEETAH_BUILD_TESTS with zero property changes.
if(CHEETAH_BUILD_TESTS OR _cheetah_want_pgo_train)
    if(BUILD_SHARED_LIBS)
        add_library(cheetah_internal_static STATIC
            ${CHEETAH_BASELINE_SOURCES}
            ${CHEETAH_SIMD_LEAF_SOURCES}
        )
        target_compile_definitions(cheetah_internal_static PRIVATE ${CHEETAH_ISA_DEFINES})
        if(CHEETAH_ENABLE_POOL_DIAG)
            target_compile_definitions(cheetah_internal_static PRIVATE CHEETAH_ENABLE_POOL_DIAG=1)
        endif()
        target_compile_features(cheetah_internal_static
            PRIVATE cxx_std_20
            INTERFACE "$<$<BOOL:$<CXX_COMPILER_ID>>:cxx_std_20>"
        )
        set_target_properties(cheetah_internal_static PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
            POSITION_INDEPENDENT_CODE ON
            UNITY_BUILD OFF
        )
        if(_cheetah_pgo_active)
            # Match libcheetah.so hidden visibility strictly during PGO so GCC/Clang CFGs match 1:1.
            set_target_properties(cheetah_internal_static PROPERTIES
                C_VISIBILITY_PRESET hidden
                CXX_VISIBILITY_PRESET hidden
                VISIBILITY_INLINES_HIDDEN ON
            )
        endif()
        _cheetah_disable_ipo_all_configs(cheetah_internal_static)
        target_include_directories(cheetah_internal_static
            PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
        )
        if(MSVC)
            target_compile_options(cheetah_internal_static PRIVATE ${CHEETAH_WARN_FLAGS} /EHs-c- /D_HAS_EXCEPTIONS=0 /GR- $<$<CXX_COMPILER_ID:MSVC>:/GL-> $<$<CXX_COMPILER_ID:Clang>:-fno-lto> $<$<CONFIG:Release>:/O2> $<$<CONFIG:RelWithDebInfo>:/O2>)
        else()
            target_compile_options(cheetah_internal_static PRIVATE ${CHEETAH_WARN_FLAGS} -fno-exceptions ${_cheetah_no_rtti_flags} -fno-lto $<$<CONFIG:Release>:-O3> $<$<CONFIG:RelWithDebInfo>:-O3>)
        endif()
        if(_cheetah_pgo_active)
            target_compile_options(cheetah_internal_static PRIVATE -fno-lto)
            if(_cheetah_pgo_mode STREQUAL "GENERATE")
                target_link_options(cheetah_internal_static INTERFACE ${_cheetah_pgo_runtime_link_flags})
            endif()
        endif()
        if(TARGET Threads::Threads)
            target_link_libraries(cheetah_internal_static PUBLIC Threads::Threads)
        endif()
        if(CHEETAH_ARCH_ARM32 AND NOT _cheetah_atomic64_native)
            target_link_libraries(cheetah_internal_static PUBLIC atomic)
        endif()
        set(_cheetah_internal_test_lib cheetah_internal_static)
    else()
        set(_cheetah_internal_test_lib cheetah)
    endif()

    function(_cheetah_add_internal_cpp_target target_name src_file register_ctest)
        add_executable(${target_name} "${src_file}")
        set_target_properties(${target_name} PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        target_link_libraries(${target_name} PRIVATE ${_cheetah_internal_test_lib})
        target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/internal)
        target_compile_definitions(${target_name} PRIVATE ${CHEETAH_ISA_DEFINES})
        if(CHEETAH_ENABLE_POOL_DIAG)
            target_compile_definitions(${target_name} PRIVATE CHEETAH_ENABLE_POOL_DIAG=1)
        endif()
        if(MSVC)
            target_compile_options(${target_name} PRIVATE
                ${CHEETAH_WARN_FLAGS}
                /GR-
                ${CHEETAH_X86_BASELINE_TARGET_FLAGS}
                $<$<CONFIG:Release>:/O2>
                $<$<CONFIG:RelWithDebInfo>:/O2>
            )
        else()
            target_compile_options(${target_name} PRIVATE
                ${CHEETAH_WARN_FLAGS}
                ${_cheetah_no_rtti_flags}
                ${CHEETAH_X86_BASELINE_TARGET_FLAGS}
                $<$<CONFIG:Release>:-O3>
                $<$<CONFIG:RelWithDebInfo>:-O3>
            )
        endif()
        if(_cheetah_pgo_active)
            _cheetah_disable_ipo_all_configs(${target_name})
            target_compile_options(${target_name} PRIVATE -fno-lto)
            target_link_options(${target_name} PRIVATE -fno-lto)
        endif()
        if(register_ctest)
            add_test(NAME ${target_name} COMMAND ${target_name})
        endif()
    endfunction()
endif()

if(_cheetah_want_pgo_train)
    _cheetah_add_internal_cpp_target(pgo_train_cheetah tools/pgo_train_cheetah.cpp FALSE)
endif()

if(CHEETAH_BUILD_TESTS)
    enable_testing()

    # Pure C11 header & linkage verification (ensures include/cheetah.h compiles and links
    # cleanly in strict C11 with a pure C linker on Unix/MinGW).
    add_executable(cheetah_c11_api_test tests/cheetah_c11_test.c)
    set_target_properties(cheetah_c11_api_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    if(MSVC)
        set_target_properties(cheetah_c11_api_test PROPERTIES LINKER_LANGUAGE CXX)
    elseif(NOT BUILD_SHARED_LIBS AND _cheetah_pgo_active AND _cheetah_pgo_mode STREQUAL "GENERATE" AND NOT CMAKE_C_COMPILER_ID STREQUAL CMAKE_CXX_COMPILER_ID)
        set_target_properties(cheetah_c11_api_test PROPERTIES LINKER_LANGUAGE CXX)
        _cheetah_disable_ipo_all_configs(cheetah_c11_api_test)
        target_compile_options(cheetah_c11_api_test PRIVATE -fno-lto)
        target_link_options(cheetah_c11_api_test PRIVATE -fno-lto)
    endif()
    target_link_libraries(cheetah_c11_api_test PRIVATE cheetah::cheetah)
    if(MSVC)
        target_compile_options(cheetah_c11_api_test PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_C_TARGET_FLAGS})
    else()
        target_compile_options(cheetah_c11_api_test PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_C_TARGET_FLAGS} -Wpedantic)
    endif()
    add_test(NAME cheetah_c11_api_test COMMAND cheetah_c11_api_test)

    # BUG-03 / BUG-31: Pure C11 -fshort-enums ABI test (verifies fixed 4B enum widths and
    # zero padding contamination in CheetahOptions under -fshort-enums).
    if(NOT MSVC)
        check_c_compiler_flag("-fshort-enums" _cheetah_c_has_short_enums)
        if(_cheetah_c_has_short_enums)
            add_executable(cheetah_c11_short_enums_test tests/cheetah_c11_test.c)
            set_target_properties(cheetah_c11_short_enums_test PROPERTIES
                C_STANDARD 11
                C_STANDARD_REQUIRED ON
                C_EXTENSIONS OFF
            )
            if(NOT BUILD_SHARED_LIBS AND _cheetah_pgo_active AND _cheetah_pgo_mode STREQUAL "GENERATE" AND NOT CMAKE_C_COMPILER_ID STREQUAL CMAKE_CXX_COMPILER_ID)
                set_target_properties(cheetah_c11_short_enums_test PROPERTIES LINKER_LANGUAGE CXX)
                _cheetah_disable_ipo_all_configs(cheetah_c11_short_enums_test)
                target_compile_options(cheetah_c11_short_enums_test PRIVATE -fno-lto)
                target_link_options(cheetah_c11_short_enums_test PRIVATE -fno-lto)
            endif()
            target_link_libraries(cheetah_c11_short_enums_test PRIVATE cheetah::cheetah)
            target_compile_options(cheetah_c11_short_enums_test PRIVATE
                ${CHEETAH_WARN_FLAGS}
                ${CHEETAH_X86_BASELINE_C_TARGET_FLAGS}
                -Wpedantic
                -fshort-enums
            )
            add_test(NAME cheetah_c11_short_enums_test COMMAND cheetah_c11_short_enums_test)
        endif()
    endif()

    add_executable(cheetah_tests tests/cheetah_tests.cpp)
    target_link_libraries(cheetah_tests PRIVATE cheetah::cheetah)
    if(MSVC)
        target_compile_options(cheetah_tests PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} $<$<CONFIG:Release>:/O2>)
    else()
        target_compile_options(cheetah_tests PRIVATE ${CHEETAH_WARN_FLAGS} ${CHEETAH_X86_BASELINE_TARGET_FLAGS} $<$<CONFIG:Release>:-O3>)
    endif()
    add_test(NAME cheetah_tests COMMAND cheetah_tests)

    _cheetah_add_internal_cpp_target(cheetah_internal_tests tests/cheetah_internal_tests.cpp TRUE)

    # Conditional Track 1-5 regression tests & #987 A/B benchmark harness (guarded with EXISTS
    # so Track 0 builds standalone cleanly before parallel tracks create their files).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime.cpp")
        _cheetah_add_internal_cpp_target(test_runtime tests/test_runtime.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_small_repair.cpp")
        _cheetah_add_internal_cpp_target(test_small_repair tests/test_small_repair.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quotient32.cpp")
        _cheetah_add_internal_cpp_target(test_quotient32 tests/test_quotient32.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_portable.cpp")
        _cheetah_add_internal_cpp_target(test_portable tests/test_portable.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ec_candidate.cpp")
        _cheetah_add_internal_cpp_target(test_ec_candidate tests/test_ec_candidate.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity_update_fastpaths.cpp")
        _cheetah_add_internal_cpp_target(test_parity_update_fastpaths tests/test_parity_update_fastpaths.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_scrub_witness.cpp")
        _cheetah_add_internal_cpp_target(test_scrub_witness tests/test_scrub_witness.cpp TRUE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_ab.cpp")
        _cheetah_add_internal_cpp_target(bench_ab tests/bench_ab.cpp FALSE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_10plus6_isal.cpp")
        _cheetah_add_internal_cpp_target(bench_10plus6_isal tests/bench_10plus6_isal.cpp FALSE)
        set(_cheetah_isal_hints "")
        if(CHEETAH_ISAL_ROOT)
            list(APPEND _cheetah_isal_hints "${CHEETAH_ISAL_ROOT}")
        endif()
        if(DEFINED ENV{CHEETAH_ISAL_ROOT} AND NOT "$ENV{CHEETAH_ISAL_ROOT}" STREQUAL "")
            list(APPEND _cheetah_isal_hints "$ENV{CHEETAH_ISAL_ROOT}")
        endif()
        if(DEFINED ENV{ISAL_ROOT} AND NOT "$ENV{ISAL_ROOT}" STREQUAL "")
            list(APPEND _cheetah_isal_hints "$ENV{ISAL_ROOT}")
        endif()
        find_library(CHEETAH_ISAL_LIBRARY NAMES libisal.a isal HINTS ${_cheetah_isal_hints} PATH_SUFFIXES lib lib64)
        find_path(CHEETAH_ISAL_INCLUDE_DIR NAMES isa-l/erasure_code.h erasure_code.h HINTS ${_cheetah_isal_hints} PATH_SUFFIXES include)
        if(CHEETAH_ISAL_LIBRARY AND CHEETAH_ISAL_INCLUDE_DIR)
            target_compile_definitions(bench_10plus6_isal PRIVATE CHEETAH_BENCH_HAS_ISAL=1)
            if(EXISTS "${CHEETAH_ISAL_INCLUDE_DIR}/isa-l/erasure_code.h")
                target_compile_definitions(bench_10plus6_isal PRIVATE CHEETAH_ISAL_HEADER_SUBDIR=1)
            else()
                target_compile_definitions(bench_10plus6_isal PRIVATE CHEETAH_ISAL_HEADER_SUBDIR=0)
            endif()
            target_include_directories(bench_10plus6_isal PRIVATE "${CHEETAH_ISAL_INCLUDE_DIR}")
            target_link_libraries(bench_10plus6_isal PRIVATE "${CHEETAH_ISAL_LIBRARY}")
            if(UNIX AND NOT APPLE)
                get_filename_component(_cheetah_isal_libdir "${CHEETAH_ISAL_LIBRARY}" DIRECTORY)
                set_target_properties(bench_10plus6_isal PROPERTIES BUILD_RPATH "${_cheetah_isal_libdir}")
            endif()
        else()
            target_compile_definitions(bench_10plus6_isal PRIVATE CHEETAH_BENCH_HAS_ISAL=0)
        endif()
    endif()

    if(CHEETAH_BUILD_CLI)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(
                NAME cheetah_cli_test
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cheetah_cli_test.py
                        ${CMAKE_CROSSCOMPILING_EMULATOR}
                        $<TARGET_FILE:cheetah_cli>
            )
        endif()
    endif()
endif()

if(CHEETAH_INSTALL AND _cheetah_pgo_mode STREQUAL "GENERATE")
    message(STATUS "Cheetah PGO: skipping install targets during CHEETAH_PGO_MODE=GENERATE")
endif()
if(CHEETAH_INSTALL AND NOT _cheetah_pgo_mode STREQUAL "GENERATE")
    install(TARGETS cheetah
        EXPORT cheetahTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    if(CHEETAH_BUILD_CLI)
        install(TARGETS cheetah_cli
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            BUNDLE DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()
    install(FILES
        include/cheetah.h
        include/cheetah.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(FILES
        include/cheetah/scrub.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cheetah
    )

    # BUG-14: Keep package-config export destination normalized and prefix-relative whenever
    # LIBDIR escapes the prefix via `..` (e.g. ../lib) or mixes absolute LIBDIR with relative
    # INCLUDEDIR so exported targets always resolve _IMPORT_PREFIX cleanly on relocation.
    set(_cheetah_libdir_norm "${CMAKE_INSTALL_LIBDIR}")
    if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        cmake_path(NORMAL_PATH _cheetah_libdir_norm)
    endif()
    if(_cheetah_libdir_norm STREQUAL "." OR _cheetah_libdir_norm STREQUAL "")
        set(_cheetah_cmake_pkg_base "cmake")
    else()
        set(_cheetah_cmake_pkg_base "${_cheetah_libdir_norm}/cmake")
    endif()
    if((IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" AND NOT IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}") OR
       _cheetah_libdir_norm MATCHES "^\\.\\.(/|$)")
        set(_cheetah_datadir_norm "${CMAKE_INSTALL_DATADIR}")
        if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_DATADIR}")
            cmake_path(NORMAL_PATH _cheetah_datadir_norm)
        endif()
        if(IS_ABSOLUTE "${CMAKE_INSTALL_DATADIR}" OR _cheetah_datadir_norm MATCHES "^\\.\\.(/|$)")
            set(_cheetah_cmake_pkg_base "share/cmake")
        elseif(_cheetah_datadir_norm STREQUAL "." OR _cheetah_datadir_norm STREQUAL "")
            set(_cheetah_cmake_pkg_base "cmake")
        else()
            set(_cheetah_cmake_pkg_base "${_cheetah_datadir_norm}/cmake")
        endif()
    endif()

    install(EXPORT cheetahTargets
        FILE cheetahTargets.cmake
        NAMESPACE cheetah::
        DESTINATION ${_cheetah_cmake_pkg_base}/cheetah
    )
    configure_package_config_file(
        cmake/cheetahConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfig.cmake
        INSTALL_DESTINATION ${_cheetah_cmake_pkg_base}/cheetah
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/cheetahConfigVersion.cmake
        DESTINATION ${_cheetah_cmake_pkg_base}/cheetah
    )

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(CHEETAH_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(CHEETAH_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    elseif(_cheetah_libdir_norm MATCHES "^\\.\\.(/|$)")
        set(CHEETAH_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(CHEETAH_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
    else()
        file(RELATIVE_PATH _cheetah_pc_rel_prefix
            "/${_cheetah_libdir_norm}/pkgconfig"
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
            if(APPLE OR ANDROID)
                list(APPEND _cheetah_pc_private_list "-lc++")
            elseif(UNIX OR MINGW)
                list(APPEND _cheetah_pc_private_list "-lstdc++")
            endif()
        endif()
        if(NOT CHEETAH_ARCH_WASM32)
            if(CMAKE_THREAD_LIBS_INIT)
                list(APPEND _cheetah_pc_private_list "${CMAKE_THREAD_LIBS_INIT}")
            elseif((UNIX AND NOT APPLE AND NOT ANDROID) OR MINGW)
                list(APPEND _cheetah_pc_private_list "-lpthread")
            endif()
        endif()
        if((UNIX AND NOT APPLE) OR MINGW)
            list(APPEND _cheetah_pc_private_list "-lm")
        endif()
        list(REMOVE_DUPLICATES _cheetah_pc_private_list)
    endif()
    string(JOIN " " CHEETAH_PC_LIBS_PRIVATE ${_cheetah_pc_private_list})
    if(NOT BUILD_SHARED_LIBS AND CHEETAH_PC_LIBS_PRIVATE)
        set(CHEETAH_PC_RUNTIME " ${CHEETAH_PC_LIBS_PRIVATE}")
        set(CHEETAH_PC_LIBS_PRIVATE "")
    endif()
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

# Forward hook for optional libFuzzer suite (S3: cmake/fuzz.cmake + fuzz/) so CMakeLists.txt
# stays frozen across parallel tracks.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/fuzz.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/fuzz.cmake")
endif()

option(CHEETAH_ENABLE_CUDA "Build CUDA acceleration" OFF)
option(CHEETAH_ENABLE_KVRS "Build soft Reed-Solomon decoding" OFF)
if(CHEETAH_ENABLE_CUDA OR CHEETAH_ENABLE_KVRS)
    add_subdirectory(companions)
endif()
