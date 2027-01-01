#!/usr/bin/env bash
# Build freestanding 0-import WebAssembly SIMD128 & Scalar reactor modules for Cheetah-RS:
#   - cheetah_simd128.wasm (-msimd128 per-TU SIMD128 leaf + -mno-simd128 baseline)
#   - cheetah_scalar.wasm  (pure -mno-simd128 scalar baseline, 0 v128 instructions)
# Set WASM_RELAXED_SIMD=ON for an additional *_relaxed_simd128.wasm.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${BUILD_ROOT:-${REPO_ROOT}/build-wasm}"
OUT_DIR="${CHEETAH_WASM_OUT_DIR:-${BUILD_ROOT}/dist}"
JOBS="${JOBS:-4}"

WASI_SYSROOT="${WASI_SYSROOT:-}"
if [[ -z "${WASI_SYSROOT}" ]]; then
    for cand in "${WASI_SDK_PATH:-}/share/wasi-sysroot" "/opt/wasi-sdk/share/wasi-sysroot" "/usr/share/wasi-sysroot"; do
        if [[ -d "${cand}" ]]; then
            WASI_SYSROOT="${cand}"
            break
        fi
    done
fi
if [[ -z "${WASI_SYSROOT}" || ! -d "${WASI_SYSROOT}" ]]; then
    echo "ERROR: WASI_SYSROOT not found; set WASI_SYSROOT=/path/to/wasi-sysroot" >&2
    exit 1
fi

WASM_CLANG_RESOURCE_DIR="${WASM_CLANG_RESOURCE_DIR:-}"

CC_BIN="${CC:-}"
if [[ -z "${CC_BIN}" ]]; then
    for c in clang-20 clang-19 clang-18 clang; do
        if command -v "${c}" >/dev/null 2>&1; then CC_BIN="${c}"; break; fi
    done
fi
CXX_BIN="${CXX:-}"
if [[ -z "${CXX_BIN}" ]]; then
    for c in clang++-20 clang++-19 clang++-18 clang++; do
        if command -v "${c}" >/dev/null 2>&1; then CXX_BIN="${c}"; break; fi
    done
fi

RES_ARGS=()
if [[ -n "${WASM_CLANG_RESOURCE_DIR}" ]]; then
    RES_ARGS+=("-resource-dir=${WASM_CLANG_RESOURCE_DIR}")
fi

EXPORTS=(
    malloc
    free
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
EXPORT_LDFLAGS=()
for sym in "${EXPORTS[@]}"; do
    EXPORT_LDFLAGS+=("-Wl,--export=${sym}")
done

mkdir -p "${BUILD_ROOT}" "${OUT_DIR}"

STUBS_OBJ="${BUILD_ROOT}/wasi_freestanding_stubs.o"
"${CC_BIN}" --target=wasm32-wasi --sysroot="${WASI_SYSROOT}" "${RES_ARGS[@]}" \
    -O3 -mno-simd128 -fno-lto -Wall -Wextra -Werror \
    -c "${REPO_ROOT}/cmake/wasi_freestanding_stubs.c" -o "${STUBS_OBJ}"

build_variant() {
    local name="$1"
    local simd_opt="$2"
    local relaxed_opt="${3:-OFF}"
    local bdir="${BUILD_ROOT}/${name}"
    local out_wasm="${OUT_DIR}/cheetah_${name}.wasm"

    cmake -S "${REPO_ROOT}" -B "${bdir}" \
        -DCMAKE_TOOLCHAIN_FILE="${REPO_ROOT}/cmake/wasm32.toolchain.cmake" \
        -DCHEETAH_WASM_RELAXED_SIMD="${relaxed_opt}" \
        -DWASI_SYSROOT="${WASI_SYSROOT}" \
        -DWASM_CLANG_RESOURCE_DIR="${WASM_CLANG_RESOURCE_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DCHEETAH_ENABLE_WASM_SIMD128="${simd_opt}" \
        -DCHEETAH_BUILD_TESTS=OFF \
        -DCHEETAH_BUILD_EXAMPLES=OFF \
        -DCHEETAH_BUILD_CLI=OFF \
        -DCHEETAH_INSTALL=OFF

    cmake --build "${bdir}" -j "${JOBS}"

    "${CXX_BIN}" --target=wasm32-wasi --sysroot="${WASI_SYSROOT}" "${RES_ARGS[@]}" \
        -O3 -fno-exceptions -fno-rtti -fno-lto -mexec-model=reactor \
        -Wl,--no-entry -Wl,--stack-first -Wl,-z,stack-size=262144 -Wl,--gc-sections -Wl,--strip-all \
        "${EXPORT_LDFLAGS[@]}" \
        "${bdir}/libcheetah.a" \
        "${STUBS_OBJ}" \
        -o "${out_wasm}"
}

build_variant "simd128" "ON"
build_variant "scalar"  "OFF"
if [[ "${WASM_RELAXED_SIMD:-${CHEETAH_WASM_RELAXED_SIMD:-OFF}}" == ON ]]; then
    build_variant relaxed_simd128 ON ON
fi

python3 -B "${REPO_ROOT}/tests/audit_isa.py" \
    --build-dir "${BUILD_ROOT}/simd128" \
    --hooks-off \
    --wasm-simd-module "${OUT_DIR}/cheetah_simd128.wasm" \
    --wasm-scalar-module "${OUT_DIR}/cheetah_scalar.wasm"

python3 -B "${REPO_ROOT}/tests/audit_isa.py" \
    --build-dir "${BUILD_ROOT}/scalar" \
    --hooks-off

if [[ "${WASM_RELAXED_SIMD:-${CHEETAH_WASM_RELAXED_SIMD:-OFF}}" == ON ]]; then
    python3 -B "${REPO_ROOT}/tests/audit_isa.py" \
        --build-dir "${BUILD_ROOT}/relaxed_simd128" \
        --hooks-off \
        --allow-wasm-relaxed-simd \
        --wasm-simd-module "${OUT_DIR}/cheetah_relaxed_simd128.wasm"
    ls -lh "${OUT_DIR}/cheetah_relaxed_simd128.wasm"
fi

ls -lh "${OUT_DIR}/cheetah_simd128.wasm" "${OUT_DIR}/cheetah_scalar.wasm"
