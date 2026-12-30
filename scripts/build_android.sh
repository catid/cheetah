#!/usr/bin/env bash
# Cross-compile Cheetah for Android NDK (arm64-v8a, armeabi-v7a, x86_64)
# with mandatory Android 15+ 16 KiB ELF page alignment (-Wl,-z,max-page-size=16384).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "${NDK_DIR}" || ! -f "${NDK_DIR}/build/cmake/android.toolchain.cmake" ]]; then
    echo "ERROR: Set ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to a valid Android NDK r23+ path." >&2
    exit 1
fi

OUT_BASE="${1:-${ROOT_DIR}/build-android}"
API_LEVEL="${ANDROID_API_LEVEL:-24}"
ABIS=(${ANDROID_ABIS:-arm64-v8a armeabi-v7a x86_64})

for abi in "${ABIS[@]}"; do
    bdir="${OUT_BASE}/${abi}"
    cmake -S "${ROOT_DIR}" -B "${bdir}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI="${abi}" \
        -DANDROID_PLATFORM="android-${API_LEVEL}" \
        -DCHEETAH_ANDROID_16K_PAGES=ON \
        -DBUILD_SHARED_LIBS=ON \
        -DCHEETAH_BUILD_TESTS=OFF \
        -DCHEETAH_BUILD_CLI=OFF \
        -DCHEETAH_BUILD_EXAMPLES=OFF
    cmake --build "${bdir}" --config Release --parallel

    so_path="$(find "${bdir}" -maxdepth 2 -name "libcheetah.so*" -type f | head -n 1)"
    if [[ -z "${so_path}" || ! -f "${so_path}" ]]; then
        echo "ERROR: ${abi}: build failed to produce libcheetah.so under ${bdir}" >&2
        exit 1
    fi
    readelf_bin="$(find "${NDK_DIR}/toolchains/llvm/prebuilt" -name "llvm-readelf" -type f | head -n 1 || true)"
    if [[ -z "${readelf_bin}" ]]; then
        readelf_bin="$(command -v llvm-readelf || command -v readelf || true)"
    fi
    if [[ -z "${readelf_bin}" || ! -x "${readelf_bin}" ]]; then
        echo "ERROR: ${abi}: neither NDK llvm-readelf nor system readelf is executable" >&2
        exit 1
    fi
    if "${readelf_bin}" -W -l "${so_path}" | python3 -B -c '
import sys
loads = 0
for line in sys.stdin:
    parts = line.split()
    if parts and parts[0] == "LOAD":
        loads += 1
        align = int(parts[-1], 0)
        if align < 0x4000:
            sys.stderr.write(f"LOAD segment align {hex(align)} < 0x4000: {line}")
            sys.exit(1)
if loads == 0:
    sys.stderr.write("No ELF LOAD segments found in readelf output\n")
    sys.exit(1)
'; then
        echo "[PASS] ${abi}: ${so_path} LOAD segment alignment >= 16 KiB (0x4000)"
    else
        echo "ERROR: ${abi}: ${so_path} failed 16 KiB LOAD segment alignment!" >&2
        exit 1
    fi
done
