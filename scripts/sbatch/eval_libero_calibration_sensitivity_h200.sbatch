#!/bin/bash
#SBATCH --job-name=g3_calib_probe
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=h200_tandon
#SBATCH --gres=gpu:h200:1
#SBATCH --export=NONE

set -euo pipefail

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
GEO_ROOT=/scratch/yp2841/geometry-vla
CONFIG_NAME=pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2
SOURCE_CKPT=${REPO_ROOT}/checkpoints/paper_main_4suite_30k/30000
JOB_TMP_ROOT="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_calib_probe_${SLURM_JOB_ID}"
SERVED_CKPT="${JOB_TMP_ROOT}/checkpoint"
OUTPUT_PATH="${REPO_ROOT}/logs/eval_libero_calibration_sensitivity/g3vla_pi0_main_30k/paired_probe_${SLURM_JOB_ID}.json"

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

mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" \
  "${XDG_STATE_HOME}" "${MPLCONFIGDIR}" "${LIBERO_CONFIG_PATH}" \
  "${SERVED_CKPT}/assets/glbreeze" "$(dirname "${OUTPUT_PATH}")"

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

nvidia-smi -L
python -u scripts/eval_libero_calibration_sensitivity.py \
  --config-name "${CONFIG_NAME}" \
  --checkpoint-dir "${SERVED_CKPT}" \
  --output-path "${OUTPUT_PATH}"

echo "Calibration sensitivity probe complete: ${OUTPUT_PATH}"
