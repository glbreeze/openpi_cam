#!/bin/bash
#SBATCH --job-name=g3_tau_eval
#SBATCH --output=/scratch/yp2841/slurm/%x-%A_%a.out
#SBATCH --error=/scratch/yp2841/slurm/%x-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --account=torch_pr_1058_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --array=0-23%3
#SBATCH --export=NONE

set -euo pipefail

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
GEO_ROOT=/scratch/yp2841/geometry-vla
CONFIG_NAME=pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2
TAUS=(0.05 0.1 0.2 0.3 0.4 0.5)
TAU_SLUGS=(tau0p05 tau0p1 tau0p2 tau0p3 tau0p4 tau0p5)
SUITES=(libero_spatial libero_object libero_goal libero_10)
array_id=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}

if ((array_id < 0 || array_id >= 24)); then
  echo "Invalid array index: ${array_id}" >&2
  exit 2
fi

tau_id=$((array_id / 4))
suite_id=$((array_id % 4))
TAU=${TAUS[$tau_id]}
TAU_SLUG=${TAU_SLUGS[$tau_id]}
SUITE_NAME=${SUITES[$suite_id]}
MODEL_NAME="g3vla_pi0_${TAU_SLUG}_30k"
case "${TAU_SLUG}" in
  tau0p1)
    MODEL_NAME=g3vla_pi0_main_tau0p1_30k
    SOURCE_CKPT="${REPO_ROOT}/checkpoints/paper_main_4suite_30k/30000"
    ;;
  tau0p2|tau0p5)
    EXP_NAME="tau_ablation_${TAU_SLUG}_stage2_637_h200_4gpu_b32_30k_20260807"
    SOURCE_CKPT="${REPO_ROOT}/checkpoints/${CONFIG_NAME}/${EXP_NAME}/30000"
    ;;
  tau0p05|tau0p3|tau0p4)
    EXP_NAME="tau_ablation_${TAU_SLUG}_stage2_637_h200_4gpu_b32_30k_20260808"
    SOURCE_CKPT="${REPO_ROOT}/checkpoints/${CONFIG_NAME}/${EXP_NAME}/30000"
    ;;
  *)
    echo "Unsupported tau slug: ${TAU_SLUG}" >&2
    exit 2
    ;;
esac
NUM_TRIALS_PER_TASK=50
NUM_PARALLEL_CLIENTS=4
REPLAN_STEPS=5
RESIZE_SIZE=224
NUM_STEPS_WAIT=10
SEED=7
PORT=$((19500 + SLURM_JOB_ID % 1000))
SERVER_START_TIMEOUT=600

[[ -f "${SOURCE_CKPT}/model.safetensors" ]] || {
  echo "Missing completed tau checkpoint: ${SOURCE_CKPT}/model.safetensors" >&2
  exit 1
}

JOB_TMP_ROOT="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_tau_eval_${SLURM_ARRAY_JOB_ID}_${array_id}"
SERVED_CKPT="${JOB_TMP_ROOT}/checkpoint"
export TMPDIR="${JOB_TMP_ROOT}/tmp"
export XDG_CACHE_HOME="${JOB_TMP_ROOT}/xdg_cache"
export XDG_CONFIG_HOME="${JOB_TMP_ROOT}/xdg_config"
export XDG_STATE_HOME="${JOB_TMP_ROOT}/xdg_state"
export MPLCONFIGDIR="${JOB_TMP_ROOT}/mplconfig"
export LIBERO_CONFIG_PATH="${JOB_TMP_ROOT}/libero_config"
export HF_HOME="${GEO_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export OPENPI_DATA_HOME="${GEO_ROOT}/.cache/openpi"
export HF_LEROBOT_HOME="${GEO_ROOT}"
export TORCH_HOME="${GEO_ROOT}/.cache/torch"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/third_party/libero:${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export USE_TF=0
export TRANSFORMERS_NO_TF=1

LOG_ROOT="${REPO_ROOT}/logs/eval_libero_tau_ablation/${TAU_SLUG}/${SUITE_NAME}"
SHARD_SUMMARY_ROOT="${LOG_ROOT}/summary/${SLURM_JOB_ID}"
AGGREGATE_SUMMARY_PATH="${LOG_ROOT}/summary/aggregate_${SLURM_JOB_ID}.json"
SERVER_LOG="${LOG_ROOT}/server_${SLURM_JOB_ID}.log"

mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" \
  "${XDG_STATE_HOME}" "${MPLCONFIGDIR}" "${LIBERO_CONFIG_PATH}" \
  "${SERVED_CKPT}/assets/glbreeze" "${SHARD_SUMMARY_ROOT}"

ln -s "${SOURCE_CKPT}/model.safetensors" "${SERVED_CKPT}/model.safetensors"
ln -s "${SOURCE_CKPT}/metadata.pt" "${SERVED_CKPT}/metadata.pt"
ln -s "${SOURCE_CKPT}/assets/glbreeze/libero_cam_v2" "${SERVED_CKPT}/assets/glbreeze/libero_cam_v2"
ln -s "${SOURCE_CKPT}/assets/glbreeze/libero_cam_v2" "${SERVED_CKPT}/assets/glbreeze/libero_object_cam_v3"

cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${REPO_ROOT}/third_party/libero/libero/libero
bddl_files: ${REPO_ROOT}/third_party/libero/libero/libero/bddl_files
init_states: ${REPO_ROOT}/third_party/libero/libero/libero/init_files
datasets: ${GEO_ROOT}/libero_cam_rlds
assets: ${REPO_ROOT}/third_party/libero/libero/libero/assets
EOF

cd "${REPO_ROOT}"
source "${REPO_ROOT}/.venv/bin/activate"

echo "tau: ${TAU}"
echo "checkpoint: ${SOURCE_CKPT}"
echo "suite: ${SUITE_NAME}"
echo "trials: ${NUM_TRIALS_PER_TASK} per task"
echo "summary: ${AGGREGATE_SUMMARY_PATH}"
nvidia-smi -L

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python -u scripts/serve_policy.py \
  --port "${PORT}" \
  --batch_max_size "${NUM_PARALLEL_CLIENTS}" \
  --batch_timeout_ms 5 \
  policy:checkpoint \
  --policy.config "${CONFIG_NAME}" \
  --policy.dir "${SERVED_CKPT}" > "${SERVER_LOG}" 2>&1 &
server_pid=$!
trap 'kill "${server_pid}" 2>/dev/null || true; wait "${server_pid}" 2>/dev/null || true' EXIT

deadline=$((SECONDS + SERVER_START_TIMEOUT))
while ! python -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', ${PORT}))" 2>/dev/null; do
  if ! kill -0 "${server_pid}" 2>/dev/null; then
    echo "Policy server exited before becoming ready." >&2
    tail -n 100 "${SERVER_LOG}" >&2 || true
    exit 1
  fi
  if ((SECONDS > deadline)); then
    echo "Timed out waiting for policy server." >&2
    tail -n 100 "${SERVER_LOG}" >&2 || true
    exit 1
  fi
  sleep 1
done

task_count=$(python -c "
import contextlib, io
from libero.libero import benchmark
with contextlib.redirect_stdout(io.StringIO()):
    n = benchmark.get_benchmark_dict()['${SUITE_NAME}']().n_tasks
print(n)
")
[[ "${task_count}" =~ ^[0-9]+$ && "${task_count}" -gt 0 ]] || {
  echo "Invalid task count for ${SUITE_NAME}: ${task_count}" >&2
  exit 1
}
((NUM_PARALLEL_CLIENTS > task_count)) && NUM_PARALLEL_CLIENTS=${task_count}

client_pids=()
for i in $(seq 0 $((NUM_PARALLEL_CLIENTS - 1))); do
  task_start=$((i * task_count / NUM_PARALLEL_CLIENTS))
  task_end=$(((i + 1) * task_count / NUM_PARALLEL_CLIENTS))
  ((task_start >= task_end)) && continue
  shard_summary="${SHARD_SUMMARY_ROOT}/shard_${i}.json"

  python examples/libero/main.py \
    --args.host 127.0.0.1 \
    --args.port "${PORT}" \
    --args.model-name "${MODEL_NAME}" \
    --args.task-suite-name "${SUITE_NAME}" \
    --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
    --args.task-id-start "${task_start}" \
    --args.task-id-end "${task_end}" \
    --args.replan-steps "${REPLAN_STEPS}" \
    --args.resize-size "${RESIZE_SIZE}" \
    --args.num-steps-wait "${NUM_STEPS_WAIT}" \
    --args.seed "${SEED}" \
    --args.calibration-perturbation none \
    --args.no-save-videos \
    --args.fail-on-error \
    --args.summary-out-path "${shard_summary}" &
  client_pids+=("$!")
done

client_rc=0
for pid in "${client_pids[@]}"; do
  wait "${pid}" || client_rc=$?
done
((client_rc == 0)) || { echo "At least one evaluation client failed (rc=${client_rc})." >&2; exit "${client_rc}"; }

python - "${SHARD_SUMMARY_ROOT}" "${AGGREGATE_SUMMARY_PATH}" "${TAU}" <<'PY'
import json
import pathlib
import sys

shard_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
tau = float(sys.argv[3])
paths = sorted(shard_dir.glob("shard_*.json"))
if not paths:
    raise SystemExit(f"No shard summaries in {shard_dir}")

summaries = [json.loads(path.read_text()) for path in paths]
records = [record for summary in summaries for record in summary.get("records", [])]
total_episodes = sum(int(summary.get("total_episodes", 0)) for summary in summaries)
total_successes = sum(int(summary.get("total_successes", 0)) for summary in summaries)
total_errors = sum(int(summary.get("total_errors", 0)) for summary in summaries)
out = {
    "confidence_threshold": tau,
    "model_name": summaries[0].get("model_name"),
    "task_suite_name": summaries[0]["task_suite_name"],
    "task_range": [
        min(summary["task_range"][0] for summary in summaries),
        max(summary["task_range"][1] for summary in summaries),
    ],
    "num_trials_per_task": summaries[0]["num_trials_per_task"],
    "seed": summaries[0]["seed"],
    "total_episodes": total_episodes,
    "total_successes": total_successes,
    "total_errors": total_errors,
    "total_success_rate": total_successes / total_episodes if total_episodes else 0.0,
    "records": records,
    "shard_summaries": [str(path) for path in paths],
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2) + "\n")
print(out_path)
PY

echo "Evaluation complete: ${AGGREGATE_SUMMARY_PATH}"
