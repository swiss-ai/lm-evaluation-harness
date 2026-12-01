#!/usr/bin/env bash
# Start a local Kimina Lean Server on Clariden for minif2f_lean4 evaluation.
# Stages the shared capstor Lean v4.34.0 + Mathlib build into /dev/shm (unless KIMINA_STAGE=0),
# warms REPLs with the miniF2F header, waits for /health, writes READY_FILE, and cleans up on exit.
set -euo pipefail

: "${KIMINA_INSTALL:?Set KIMINA_INSTALL to the kimina-lean-server install dir (with venv/, kimina-lean-server/, repl-v4.34.0/)}"
LEAN_ROOT="${LEAN_ROOT:-/capstor/store/cscs/swissai/infra01/lean_apertus_v2/lean-v4.34.0}"
LEAN_PROJECT="${LEAN_PROJECT:-${LEAN_ROOT}}"
LEAN_TOOLCHAIN="${LEAN_TOOLCHAIN:-${LEAN_ROOT}/elan/toolchains/leanprover--lean4---v4.34.0}"
REPL_TAG="${REPL_TAG:-v4.34.0}"
KIMINA_HOST="${KIMINA_HOST:-127.0.0.1}"
KIMINA_PORT="${KIMINA_PORT:-8100}"
KIMINA_REPLS="${KIMINA_REPLS:-32}"
KIMINA_API_KEY="${KIMINA_API_KEY:-}"
KIMINA_LOG="${KIMINA_LOG:-/tmp/kimina-${SLURM_JOB_ID:-local}.log}"
READY_FILE="${READY_FILE:-}"
KIMINA_STAGE="${KIMINA_STAGE:-1}"

PY="${KIMINA_INSTALL}/venv/bin/python"
REPL_BIN="${KIMINA_INSTALL}/repl-${REPL_TAG}/.lake/build/bin/repl"
[[ -x "${PY}" ]] || { echo "ERROR: missing Kimina Python at ${PY}" >&2; exit 1; }
[[ -x "${REPL_BIN}" ]] || { echo "ERROR: missing Lean REPL binary at ${REPL_BIN}" >&2; exit 1; }

SHM_DIR="/dev/shm/${USER}-minif2f-lean-${SLURM_JOB_ID:-$$}"
KIMINA_PID=""

cleanup() {
    local rc=$?
    set +e
    [[ -n "${KIMINA_PID}" ]] && kill "${KIMINA_PID}" 2>/dev/null && sleep 2
    pkill -u "${USER}" -f "${REPL_BIN}" 2>/dev/null || true
    rm -rf "${SHM_DIR}"
    exit "${rc}"
}
trap cleanup EXIT INT TERM

mkdir -p "${SHM_DIR}"
if [[ "${KIMINA_STAGE}" == "0" ]]; then
    KIMINA_LEAN_PATH=$(ls -d "${LEAN_PROJECT}"/.lake/packages/*/.lake/build/lib/lean | paste -sd: -)
    KIMINA_LEAN_SYSROOT="${LEAN_TOOLCHAIN}"
    echo "Lean read in place (KIMINA_STAGE=0)"
else
    echo "Staging Lean toolchain + Mathlib into ${SHM_DIR} (64 parallel workers)..."
    "${PY}" - "${LEAN_TOOLCHAIN}" "${LEAN_PROJECT}" "${SHM_DIR}" <<'PY'
import concurrent.futures
import os
import shutil
import sys
import time
from pathlib import Path

t0 = time.monotonic()
toolchain = Path(sys.argv[1])
project = Path(sys.argv[2])
dst = Path(sys.argv[3])

pairs = []
def collect(src_root: Path, dst_root: Path):
    for root, dirs, files in os.walk(src_root):
        rel = Path(root).relative_to(src_root)
        target_dir = dst_root / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            s = Path(root) / name
            d = target_dir / name
            pairs.append((s, d))

collect(toolchain, dst / "toolchain")
pkg_dirs = sorted((project / ".lake" / "packages").glob("*/.lake/build/lib/lean"))
for pkg in pkg_dirs:
    pkg_name = pkg.parents[3].name
    collect(pkg, dst / "packages" / pkg_name)

def copy_one(pair):
    s, d = pair
    if s.is_symlink():
        os.symlink(os.readlink(s), d)
    else:
        shutil.copy2(s, d)

with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
    for _ in pool.map(copy_one, pairs):
        pass

print(f"Staged {len(pairs)} files into {dst} in {time.monotonic() - t0:.1f}s", flush=True)
PY
    KIMINA_LEAN_PATH=$(ls -d "${SHM_DIR}"/packages/* | paste -sd: -)
    KIMINA_LEAN_SYSROOT="${SHM_DIR}/toolchain"
fi

# Warm all REPLs with the exact miniF2F header.
HEADER=$'import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n'
INIT_REPLS=$("${PY}" -c 'import json,sys; print(json.dumps({sys.argv[1]: int(sys.argv[2])}))' "${HEADER}" "${KIMINA_REPLS}")

(
    cd "${KIMINA_INSTALL}/kimina-lean-server"
    exec env \
        LEAN_SERVER_HOST="${KIMINA_HOST}" \
        LEAN_SERVER_PORT="${KIMINA_PORT}" \
        LEAN_SERVER_API_KEY="${KIMINA_API_KEY}" \
        LEAN_SERVER_ENVIRONMENT=prod \
        LEAN_SERVER_LOG_LEVEL=WARNING \
        LEAN_SERVER_REPL_PATH="${REPL_BIN}" \
        LEAN_SERVER_PROJECT_DIR="${SHM_DIR}" \
        LEAN_SERVER_MAX_REPLS="${KIMINA_REPLS}" \
        LEAN_SERVER_INIT_REPLS="${INIT_REPLS}" \
        LEAN_SERVER_MAX_REPL_MEM=32G \
        LEAN_SERVER_MAX_WAIT=3600 \
        LEAN_SERVER_HEADER_TIMEOUT=900 \
        LEAN_SERVER_LOG_SNIPPETS=false \
        LEAN_SERVER_MONITOR_REPLS=false \
        LEAN_SERVER_PREWARM=true \
        LEAN_SERVER_CHECK_HEADER=true \
        LEAN_SERVER_DIRECT_EXEC=true \
        LEAN_SERVER_LEAN_PATH="${KIMINA_LEAN_PATH}" \
        LEAN_SERVER_LEAN_SYSROOT="${KIMINA_LEAN_SYSROOT}" \
        PYTHONPATH="${KIMINA_INSTALL}/kimina-lean-server/client:${KIMINA_INSTALL}/kimina-lean-server" \
        "${PY}" -m server
) > "${KIMINA_LOG}" 2>&1 &
KIMINA_PID=$!

URL="http://${KIMINA_HOST}:${KIMINA_PORT}"
t0=${SECONDS}
until curl -sf "${URL}/health" > /dev/null; do
    kill -0 "${KIMINA_PID}" 2>/dev/null || { echo "ERROR: Kimina exited (see ${KIMINA_LOG})" >&2; exit 1; }
    if grep -q "Application startup failed" "${KIMINA_LOG}" 2>/dev/null; then
        echo "ERROR: Kimina startup failed (see ${KIMINA_LOG})" >&2
        exit 1
    fi
    (( SECONDS - t0 < 900 )) || { echo "ERROR: Kimina not ready after 900 s" >&2; exit 1; }
    sleep 2
done

echo "Kimina ready on ${URL} after $((SECONDS - t0)) s (${KIMINA_REPLS} REPLs)"
if [[ -n "${READY_FILE}" ]]; then
    echo "${URL}" > "${READY_FILE}"
fi
wait "${KIMINA_PID}"
