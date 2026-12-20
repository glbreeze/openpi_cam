#!/bin/bash
#SBATCH --job-name=g3_viewcal
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_1058_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --export=NONE

set -euo pipefail

SUITE_NAME=${1:?usage: sbatch infer_libero_viewpoint_calibration_pair.sbatch SUITE live|canonical_agent [TRIALS]}
REPORTED_EXTRINSICS_MODE=${2:?usage: sbatch infer_libero_viewpoint_calibration_pair.sbatch SUITE live|canonical_agent [TRIALS]}
NUM_TRIALS_PER_TASK=${3:-10}

case "${REPORTED_EXTRINSICS_MODE}" in
  live|canonical_agent) ;;
  *) echo "Invalid reported extrinsics mode: ${REPORTED_EXTRINSICS_MODE}" >&2; exit 2 ;;
esac

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
GEO_ROOT=/scratch/yp2841/geometry-vla
CONFIG_NAME=pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2
MODEL_NAME=g3vla_pi0_main_30k
SOURCE_CKPT=${REPO_ROOT}/checkpoints/paper_main_4suite_30k/30000
CAMERA_VARIATION_CONFIG=${4:-${GEO_ROOT}/LIBERO-Camera/configs/camera_variation/eval_relative_translation_5cm.json}
CAMERA_VARIATION_COUNT=${5:-3}
NUM_PARALLEL_CLIENTS=4
REPLAN_STEPS=5
RESIZE_SIZE=224
NUM_STEPS_WAIT=10
SEED=7
PORT=$((19300 + SLURM_JOB_ID % 1000))
SERVER_START_TIMEOUT=600

[[ -f "${SOURCE_CKPT}/model.safetensors" ]] || {
  echo "Missing paper checkpoint: ${SOURCE_CKPT}/model.safetensors" >&2
  exit 1
}
[[ -f "${CAMERA_VARIATION_CONFIG}" ]] || {
  echo "Missing camera variation config: ${CAMERA_VARIATION_CONFIG}" >&2
  exit 1
}

JOB_TMP_ROOT="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_viewcal_${SLURM_JOB_ID}"
SERVED_CKPT="${JOB_TMP_ROOT}/checkpoint"
export TMPDIR="${JOB_TMP_ROOT}/tmp"
export HOME="${JOB_TMP_ROOT}/home"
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
export LIBERO_CAMERA_SCRIPTS_DIR="${GEO_ROOT}/LIBERO-Camera/scripts"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

LOG_ROOT="${REPO_ROOT}/logs/eval_libero_viewpoint_calibration/${MODEL_NAME}/${REPORTED_EXTRINSICS_MODE}/${SUITE_NAME}"
SHARD_SUMMARY_ROOT="${LOG_ROOT}/summary/${SLURM_JOB_ID}"
AGGREGATE_SUMMARY_PATH="${LOG_ROOT}/summary/aggregate_${SLURM_JOB_ID}.json"
SERVER_LOG="${LOG_ROOT}/server_${SLURM_JOB_ID}.log"

mkdir -p "${TMPDIR}" "${HOME}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" \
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

echo "checkpoint: ${SOURCE_CKPT}"
echo "suite: ${SUITE_NAME}"
echo "physical camera variants: ${CAMERA_VARIATION_CONFIG}"
echo "reported extrinsics mode: ${REPORTED_EXTRINSICS_MODE}"
echo "trials: ${NUM_TRIALS_PER_TASK} per task and camera variant"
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

  python examples/libero/main_multicam.py \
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
    --args.camera-variation-config "${CAMERA_VARIATION_CONFIG}" \
    --args.camera-variation-count "${CAMERA_VARIATION_COUNT}" \
    --args.camera-variation-seed 0 \
    --args.no-camera-variation-include-original \
    --args.camera-variation-target-camera agentview \
    --args.camera-variation-validate-visibility \
    --args.reported-extrinsics-mode "${REPORTED_EXTRINSICS_MODE}" \
    --args.no-save-videos \
    --args.summary-out-path "${shard_summary}" &
  client_pids+=("$!")
done

client_rc=0
for pid in "${client_pids[@]}"; do
  wait "${pid}" || client_rc=$?
done
((client_rc == 0)) || { echo "At least one evaluation client failed (rc=${client_rc})." >&2; exit "${client_rc}"; }

python - "${SHARD_SUMMARY_ROOT}" "${AGGREGATE_SUMMARY_PATH}" <<'PY'
import json
import pathlib
import sys

shard_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
paths = sorted(shard_dir.glob("shard_*.json"))
if not paths:
    raise SystemExit(f"No shard summaries in {shard_dir}")

summaries = [json.loads(path.read_text()) for path in paths]
records = [record for summary in summaries for record in summary.get("records", [])]
per_camera = {}
for record in records:
    entry = per_camera.setdefault(
        record["camera_label"],
        {
            "camera_label": record["camera_label"],
            "variation_id": record.get("variation_id"),
            "delta_pos": record.get("delta_pos"),
            "delta_rpy_deg": record.get("delta_rpy_deg"),
            "episodes": 0,
            "successes": 0,
        },
    )
    entry["episodes"] += int(record["episodes"])
    entry["successes"] += int(record["successes"])
for entry in per_camera.values():
    entry["success_rate"] = entry["successes"] / entry["episodes"] if entry["episodes"] else None

total_episodes = sum(int(summary.get("total_episodes", 0)) for summary in summaries)
total_successes = sum(int(summary.get("total_successes", 0)) for summary in summaries)
out = {
    "model_name": summaries[0].get("model_name"),
    "task_suite_name": summaries[0]["task_suite_name"],
    "task_range": [
        min(summary["task_range"][0] for summary in summaries),
        max(summary["task_range"][1] for summary in summaries),
    ],
    "num_trials_per_task": summaries[0]["num_trials_per_task"],
    "camera_variation_config": summaries[0]["camera_variation_config"],
    "camera_variation_count": summaries[0]["camera_variation_count"],
    "reported_extrinsics_mode": summaries[0]["reported_extrinsics_mode"],
    "total_episodes": total_episodes,
    "total_successes": total_successes,
    "total_success_rate": total_successes / total_episodes if total_episodes else None,
    "per_camera": [per_camera[key] for key in sorted(per_camera)],
    "records": records,
    "shard_summaries": [str(path) for path in paths],
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2) + "\n")
print(out_path)
PY

echo "Evaluation complete: ${AGGREGATE_SUMMARY_PATH}"
