#!/usr/bin/env bash
# One-command Clariden submission wrapper for miniF2F Lean 4 (pass@32).
#
# Usage:
#   MODEL=/path/to/hf_ckpt bash scripts/minif2f_lean4/run_clariden.sh
#   MODEL=/path/to/hf_ckpt PARTITION=debug JOB_TIME=00:45:00 LIMIT=5 bash scripts/minif2f_lean4/run_clariden.sh
#   DRY_RUN=1 MODEL=/path/to/hf_ckpt bash scripts/minif2f_lean4/run_clariden.sh
set -euo pipefail

: "${MODEL:?Set MODEL=<HF checkpoint dir>}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="$(readlink -f "${MODEL}")"
RUN="${RUN:-minif2f-$(basename "${MODEL}")-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-${SCRATCH:?Set SCRATCH}/minif2f-eval/${RUN}}"
PARTITION="${PARTITION:-preemptable}"
NODES="${NODES:-2}"
JOB_TIME="${JOB_TIME:-08:00:00}"
ACCOUNT="${ACCOUNT:-infra01}"

export REPO_DIR MODEL OUT_DIR
export VLLM_EDF="${VLLM_EDF:-${REPO_DIR}/scripts/minif2f_lean4/vllm-apertus2.toml}"
export LM_EVAL_PY="${LM_EVAL_PY:-$(command -v python3)}"
export KIMINA_INSTALL="${KIMINA_INSTALL:-/capstor/store/cscs/swissai/infra01/lean_apertus_v2/kimina-install}"

mkdir -p "${OUT_DIR}/logs"
sbatch_cmd=(
    sbatch
    --account="${ACCOUNT}"
    --partition="${PARTITION}"
    --nodes="${NODES}"
    --time="${JOB_TIME}"
    --job-name="minif2f-${RUN}"
    --output="${OUT_DIR}/logs/%j.out"
    --export=ALL
    "${REPO_DIR}/scripts/minif2f_lean4/eval.sbatch"
)

echo "OUT_DIR=${OUT_DIR}"
echo "Command: ${sbatch_cmd[*]}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1: not submitting."
    exit 0
fi
"${sbatch_cmd[@]}"
