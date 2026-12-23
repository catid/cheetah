#!/usr/bin/env bash
# Stage C/C++ headers, translation units, and LICENSE files before `cargo package` / `cargo publish`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEST="${SCRIPT_DIR}/cheetah-sys/_csrc"

rm -rf "${DEST}"
mkdir -p "${DEST}"
cp -R "${REPO_ROOT}/include" "${DEST}/include"
cp -R "${REPO_ROOT}/src" "${DEST}/src"
cp -f "${REPO_ROOT}/License.md" "${SCRIPT_DIR}/cheetah-sys/LICENSE"
cp -f "${REPO_ROOT}/License.md" "${SCRIPT_DIR}/cheetah-ec/LICENSE"
echo "Staged Cheetah C/C++ sources and LICENSE into ${DEST}"
