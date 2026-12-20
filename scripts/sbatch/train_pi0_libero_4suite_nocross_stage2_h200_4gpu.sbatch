#!/bin/bash
#SBATCH --job-name=g3_nocross_s2
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=16:00:00
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=h100_tandon
#SBATCH --gres=gpu:h100:4
#SBATCH --export=NONE

set -euo pipefail

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
GEO_ROOT=/scratch/yp2841/geometry-vla
CONFIG_NAME=pi0_libero_cam_pytorch_ray_distill_fullres_4suite_nocross_stage2
EXP_NAME=pi0_libero_cam_v2_nocross_4suite_stage2_637_h100_4gpu_b32_30k
STAGE1_CKPT="${REPO_ROOT}/checkpoints/pi0_libero_cam_pytorch_ray_distill_fullres_4suite_nocross_stage1/pi0_libero_cam_v2_nocross_4suite_stage1_637_h100_4gpu_b32_5k/5000"
JOB_TMP_ROOT="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_nocross_s2_${SLURM_JOB_ID}"

[[ -f "${STAGE1_CKPT}/model.safetensors" ]] || {
  echo "Missing completed Stage-1 checkpoint: ${STAGE1_CKPT}" >&2
  exit 1
}

export TMPDIR="${JOB_TMP_ROOT}/tmp"
export HOME="${JOB_TMP_ROOT}/home"
export XDG_CACHE_HOME="${JOB_TMP_ROOT}/xdg_cache"
export XDG_CONFIG_HOME="${JOB_TMP_ROOT}/xdg_config"
export XDG_STATE_HOME="${JOB_TMP_ROOT}/xdg_state"
export HF_HOME="${GEO_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_LEROBOT_HOME=/scratch/yp2841/cache/lerobot
export OPENPI_DATA_HOME="${GEO_ROOT}/.cache/openpi"
export TORCH_HOME="${GEO_ROOT}/.cache/torch"
export PIP_CACHE_DIR="${GEO_ROOT}/.cache/pip"
export WANDB_DIR="${JOB_TMP_ROOT}/wandb"
export WANDB_CACHE_DIR="${JOB_TMP_ROOT}/wandb_cache"
export WANDB_CONFIG_DIR="${JOB_TMP_ROOT}/wandb_config"
export WANDB_DATA_DIR="${JOB_TMP_ROOT}/wandb_data"
export WANDB_ENTITY=yue-robotics
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

mkdir -p "${TMPDIR}" "${HOME}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" \
  "${XDG_STATE_HOME}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" \
  "${WANDB_DATA_DIR}"

cd "${REPO_ROOT}"
source scripts/env/activate_env.sh

SECRET_DIR="/scratch/${USER}/.secrets"
SECRET_FILE="${SECRET_DIR}/wandb.env"
[[ -d "${SECRET_DIR}" && "$(stat -c %a "${SECRET_DIR}")" == 700 ]] || {
  echo "Refusing W&B: ${SECRET_DIR} must exist with mode 700." >&2
  exit 1
}
[[ -f "${SECRET_FILE}" && "$(stat -c %a "${SECRET_FILE}")" == 600 ]] || {
  echo "Refusing W&B: ${SECRET_FILE} must exist with mode 600." >&2
  exit 1
}
set -a
source "${SECRET_FILE}"
set +a
[[ -n "${WANDB_API_KEY:-}" ]] || { echo "W&B credential file did not set WANDB_API_KEY." >&2; exit 1; }

srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" --cpu-bind=none --kill-on-bad-exit=1 \
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  scripts/train_pytorch.py "${CONFIG_NAME}" \
  --exp-name="${EXP_NAME}" \
  --project-name=g3vla_libero_rebuttal \
  --checkpoint-base-dir="${REPO_ROOT}/checkpoints" \
  --batch-size=32 \
  --num-workers=16 \
  --num-train-steps=30000 \
  --save-interval=5000 \
  --keep-period=10000 \
  --overwrite \
  --pytorch_weight_path="${STAGE1_CKPT}" \
  --data.repo_id=glbreeze/libero_cam_v2 \
  --data.assets.assets_dir="${OPENPI_PI0_LIBERO_NORM_DIR}" \
  --data.assets.asset_id=glbreeze/libero_cam_v2 \
  --data.pi3x_targets_root="${GEO_ROOT}/.cache/openpi/pi3x_targets_224/libero_cam_v2" \
  --wandb-enabled
