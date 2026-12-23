#!/usr/bin/env bash
# Stage C/C++ headers and translation units into bindings/rust/cheetah-sys/_csrc/
# before running `cargo package` for standalone crate distribution.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEST="${SCRIPT_DIR}/cheetah-sys/_csrc"

rm -rf "${DEST}"
mkdir -p "${DEST}"
cp -R "${REPO_ROOT}/include" "${DEST}/include"
cp -R "${REPO_ROOT}/src" "${DEST}/src"
echo "Staged Cheetah C/C++ sources into ${DEST}"
