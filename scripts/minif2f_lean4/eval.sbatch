#!/usr/bin/env bash
# Clariden Slurm job for evaluating Chonk on miniF2F (test + valid, pass@32) via lm_eval.
# Starts vLLM first (wait for /health), then Kimina on the head node's CPUs (avoiding
# weight-streaming OOMs), then runs lm_eval with SQLite --use_cache for preemption resume.
#SBATCH --job-name=minif2f-lean4
#SBATCH --account=infra01
#SBATCH --partition=preemptable
#SBATCH --requeue
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=800G
#SBATCH --exclusive
#SBATCH --time=08:00:00
set -euo pipefail

: "${REPO_DIR:?Set REPO_DIR to the lm-evaluation-harness checkout}"
: "${MODEL:?Set MODEL to the HF checkpoint directory}"
: "${OUT_DIR:?Set OUT_DIR to the run output directory on scratch}"
: "${VLLM_EDF:?Set VLLM_EDF to the vLLM container environment.toml}"
: "${LM_EVAL_PY:?Set LM_EVAL_PY to the Python binary with lm_eval + apertus-common installed}"
: "${KIMINA_INSTALL:?Set KIMINA_INSTALL to the kimina-lean-server install directory}"

TOKENIZER="${TOKENIZER:-${MODEL}}"
TASKS="${TASKS:-minif2f_lean4}"
MODEL_TYPE="${MODEL_TYPE:-apertus2-completions}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
VLLM_PORT="${VLLM_PORT:-8000}"
KIMINA_PORT="${KIMINA_PORT:-8100}"
KIMINA_REPLS="${KIMINA_REPLS:-32}"
MINIF2F_TIMEOUT="${MINIF2F_TIMEOUT:-120}"
MINIF2F_VERIFY_WORKERS="${MINIF2F_VERIFY_WORKERS:-32}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
API_SERVERS="${API_SERVERS:-4}"
GPU_SHARE="${GPU_SHARE:-0.92}"
LIMIT="${LIMIT:-}"
EXTRA_LM_EVAL_ARGS="${EXTRA_LM_EVAL_ARGS:-}"

NODES="${SLURM_JOB_NUM_NODES}"
TAG="${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
LOGS="${OUT_DIR}/logs"
mkdir -p "${LOGS}" "${OUT_DIR}/results" "${OUT_DIR}/cache"

pids=()
key_dir=$(mktemp -d "/dev/shm/${USER}-minif2f-key.XXXXXX")
chmod 700 "${key_dir}"
cleanup() {
    local rc=$?
    set +e
    for pid in ${pids[@]+"${pids[@]}"}; do kill "${pid}" 2>/dev/null; done
    for pid in ${pids[@]+"${pids[@]}"}; do wait "${pid}" 2>/dev/null; done
    rm -rf "${key_dir}"
    echo "== $(date '+%F %T') job ${SLURM_JOB_ID} exited with ${rc}"
    exit "${rc}"
}
trap cleanup EXIT
trap 'exit 143' TERM

# --- 1. Start vLLM first across all allocated GH200 nodes ---
nodes=($(scontrol show hostnames "${SLURM_JOB_NODELIST}"))
head_ip=$(getent ahostsv4 "${nodes[0]}" | awk 'NR == 1 {print $1}')
: "${head_ip:?Could not resolve head node IP}"
VLLM_URL="http://${head_ip}:${VLLM_PORT}"
vllm_log="${LOGS}/vllm-${TAG}.log"

srun --nodes="${NODES}" --ntasks="${NODES}" --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=288 \
    --mpi=pmix --network=disable_rdzv_get --kill-on-bad-exit=1 \
    --environment="${VLLM_EDF}" \
    --container-mounts="${SCRATCH}:${SCRATCH},${HOME}:${HOME},/capstor:/capstor,/iopsstor:/iopsstor" \
    -u bash -s -- "${head_ip}" "${MODEL}" "${NODES}" "${MAX_NUM_SEQS}" "${API_SERVERS}" "${GPU_SHARE}" "${VLLM_PORT}" \
    > "${vllm_log}" 2>&1 <<'VLLM_ROLE' &
set -euo pipefail
head_ip=$1; model=$2; node_count=$3; max_num_seqs=$4; api_servers=$5; gpu_share=$6; port=$7
local_dp=4
start_rank=$((SLURM_NODEID * local_dp))
export LOCAL_WORLD_SIZE=4 CUDA_VISIBLE_DEVICES=0,1,2,3
export XDG_CACHE_HOME="/tmp/vllm-${SLURM_JOB_ID}-${SLURM_NODEID}"
export VLLM_CACHE_ROOT="${XDG_CACHE_HOME}/vllm" FLASHINFER_WORKSPACE_BASE="${XDG_CACHE_HOME}/flashinfer"
export TORCH_HOME="${XDG_CACHE_HOME}/torch" TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export TORCHINDUCTOR_CACHE_DIR="${XDG_CACHE_HOME}/inductor" TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/extensions"
export PYTHONPYCACHEPREFIX="${XDG_CACHE_HOME}/pycache" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
mkdir -p "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
args=(
    "${model}" --host 0.0.0.0 --served-model-name chonk
    --tensor-parallel-size 1
    --data-parallel-size "$((node_count * local_dp))" --data-parallel-size-local "${local_dp}"
    --enable-expert-parallel --all2all-backend allgather_reducescatter --moe-backend triton
    --dtype bfloat16 --trust-remote-code --numa-bind
    --load-format runai_streamer
    --model-loader-extra-config '{"distributed":true,"concurrency":4,"memory_limit":17179869184}'
    --max-model-len 16384 --gpu-memory-utilization "${gpu_share}"
    --max-num-seqs "${max_num_seqs}" --max-num-batched-tokens 512
    --data-parallel-address "${head_ip}" --data-parallel-rpc-port 13345
)
if (( start_rank == 0 )); then
    args+=(--api-server-count "${api_servers}" --port "${port}")
else
    args+=(--data-parallel-start-rank "${start_rank}" --headless)
fi
exec vllm serve "${args[@]}"
VLLM_ROLE
vllm_pid=$!
pids+=("${vllm_pid}")

t0=${SECONDS}
until curl -sf --max-time 10 "${VLLM_URL}/health" > /dev/null; do
    kill -0 "${vllm_pid}" 2>/dev/null || { echo "ERROR: vLLM exited before ready (see ${vllm_log})" >&2; exit 1; }
    (( SECONDS - t0 < 2700 )) || { echo "ERROR: vLLM not ready after 45 min" >&2; exit 1; }
    sleep 15
done
echo "vLLM ready on ${VLLM_URL} after $((SECONDS - t0)) s"

# --- 2. Start Kimina on the head node's CPUs once vLLM weights are loaded ---
KIMINA_API_KEY=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
ready="${key_dir}/kimina.ready"
KIMINA_INSTALL="${KIMINA_INSTALL}" KIMINA_PORT="${KIMINA_PORT}" KIMINA_REPLS="${KIMINA_REPLS}" \
    KIMINA_API_KEY="${KIMINA_API_KEY}" KIMINA_LOG="${LOGS}/kimina-server-${TAG}.log" READY_FILE="${ready}" \
    bash "${REPO_DIR}/scripts/minif2f_lean4/kimina_local.sh" > "${LOGS}/kimina-${TAG}.log" 2>&1 &
kimina_pid=$!
pids+=("${kimina_pid}")

t0=${SECONDS}
until [[ -f "${ready}" ]]; do
    kill -0 "${kimina_pid}" 2>/dev/null || { echo "ERROR: Kimina failed (see ${LOGS}/kimina-${TAG}.log)" >&2; exit 1; }
    (( SECONDS - t0 < 1200 )) || { echo "ERROR: Kimina not ready after 20 min" >&2; exit 1; }
    sleep 5
done
export KIMINA_URL=$(cat "${ready}")
export KIMINA_API_KEY
export MINIF2F_TIMEOUT
export MINIF2F_VERIFY_WORKERS
export MINIF2F_VERDICTS_LOG="${OUT_DIR}/verdicts.jsonl"

# --- 3. Run lm_eval with SQLite request cache for preemption resume ---
NUM_CONCURRENT="${NUM_CONCURRENT:-$((NODES * 4 * MAX_NUM_SEQS))}"
MODEL_ARGS="model=chonk,base_url=${VLLM_URL}/v1/completions,tokenizer=${TOKENIZER},reasoning_effort=${REASONING_EFFORT},num_concurrent=${NUM_CONCURRENT},max_model_len=16384,timeout=1800"

cmd=(
    "${LM_EVAL_PY}" -m lm_eval
    --model "${MODEL_TYPE}"
    --model_args "${MODEL_ARGS}"
    --tasks "${TASKS}"
    --apply_chat_template
    --confirm_run_unsafe_code
    --log_samples
    --use_cache "${OUT_DIR}/cache/lm_eval_cache"
    --output_path "${OUT_DIR}/results"
)
[[ -n "${LIMIT}" ]] && cmd+=(--limit "${LIMIT}")
if [[ -n "${EXTRA_LM_EVAL_ARGS}" ]]; then
    read -r -a extra <<< "${EXTRA_LM_EVAL_ARGS}"
    cmd+=("${extra[@]}")
fi

echo "Running: ${cmd[*]}"
cd "${REPO_DIR}"
PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${cmd[@]}" 2>&1 | tee "${LOGS}/lm_eval-${TAG}.log"
