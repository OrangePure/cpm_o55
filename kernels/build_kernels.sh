#!/usr/bin/env bash
# Build OMOK MegaKernels for Ascend 950PR (28 AIC / 56 AIV) and/or Ascend 950DT (32 AIC / 64 AIV)
# Usage:
#   bash kernels/build_kernels.sh 950pr
#   bash kernels/build_kernels.sh 950dt
#   bash kernels/build_kernels.sh all
set -euo pipefail

TARGET="${1:-all}"
CANN_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann}"
if [[ -f "${CANN_HOME}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_HOME}/set_env.sh"
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"
mkdir -p "${OUT_DIR}"

CC="${BISHENG_CXX:-bisheng}"
CFLAGS=(
    --npu-arch=dav-3510
    -O2 -shared -fPIC -x cce
    "-I${CANN_HOME}/include"
    "-L${CANN_HOME}/lib64"
    -lruntime -lascendcl
)

compile_one() {
    local src="$1"
    local out="$2"
    echo "[BUILD] ${src} -> ${out}"
    "${CC}" "${CFLAGS[@]}" "${src}" -o "${out}"
}

if [[ "${TARGET}" == "950pr" || "${TARGET}" == "all" ]]; then
    compile_one "${ROOT_DIR}/kernels/ascend950pr/omok_thinker_40l_hif8.cce"  "${OUT_DIR}/libomok_thinker_40l_hif8.so"
    compile_one "${ROOT_DIR}/kernels/ascend950pr/omok_thinker_40l_w8a16.cce" "${OUT_DIR}/libomok_thinker_40l_w8a16.so"
    compile_one "${ROOT_DIR}/kernels/ascend950pr/omok_talker_20l.cce"        "${OUT_DIR}/libomok_talker_20l.so"
    compile_one "${ROOT_DIR}/kernels/ascend950pr/omok_talker_20l_hif8.cce"   "${OUT_DIR}/libomok_talker_20l_hif8.so"
fi

if [[ "${TARGET}" == "950dt" || "${TARGET}" == "all" ]]; then
    compile_one "${ROOT_DIR}/kernels/ascend950dt/omok_thinker_40l_hif8_950dt.cce" "${OUT_DIR}/libomok_thinker_40l_hif8_950dt.so"
    compile_one "${ROOT_DIR}/kernels/ascend950dt/omok_talker_20l_950dt.cce"       "${OUT_DIR}/libomok_talker_20l_950dt.so"
fi

if [[ "${TARGET}" == "common" || "${TARGET}" == "all" ]]; then
    compile_one "${ROOT_DIR}/kernels/common/test_cube_hif8_fp8.cce" "${OUT_DIR}/libtest_cube_hif8_fp8.so"
fi

ls -lh "${OUT_DIR}"/*.so
echo "[DONE] Built kernels in ${OUT_DIR}"
