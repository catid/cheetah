#!/usr/bin/env bash
# Build Cheetah.xcframework for iOS (arm64 device + arm64/x86_64 simulator).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/build-ios-xcframework}"
DEPLOY_TARGET="${IOS_DEPLOYMENT_TARGET:-15.0}"

build_slice() {
    local plat="$1"
    local bdir="${OUT_DIR}/${plat}"
    cmake -S "${ROOT_DIR}" -B "${bdir}"         -DCMAKE_BUILD_TYPE=Release         -DCMAKE_TOOLCHAIN_FILE="${ROOT_DIR}/cmake/ios.toolchain.cmake"         -DCHEETAH_IOS_PLATFORM="${plat}"         -DCMAKE_OSX_DEPLOYMENT_TARGET="${DEPLOY_TARGET}"         -DBUILD_SHARED_LIBS=OFF         -DCHEETAH_BUILD_TESTS=OFF
    cmake --build "${bdir}" --config Release --parallel
}

build_slice OS64
build_slice SIMULATORARM64
build_slice SIMULATOR64

mkdir -p "${OUT_DIR}/sim-universal"
lipo -create     "${OUT_DIR}/SIMULATORARM64/libcheetah.a"     "${OUT_DIR}/SIMULATOR64/libcheetah.a"     -output "${OUT_DIR}/sim-universal/libcheetah.a"

rm -rf "${OUT_DIR}/Cheetah.xcframework"
xcodebuild -create-xcframework     -library "${OUT_DIR}/OS64/libcheetah.a" -headers "${ROOT_DIR}/include"     -library "${OUT_DIR}/sim-universal/libcheetah.a" -headers "${ROOT_DIR}/include"     -output "${OUT_DIR}/Cheetah.xcframework"

echo "Built ${OUT_DIR}/Cheetah.xcframework"
