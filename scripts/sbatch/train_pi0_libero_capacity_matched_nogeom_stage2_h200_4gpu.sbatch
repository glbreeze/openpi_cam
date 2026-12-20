#!/bin/bash
#SBATCH --job-name=g3_capnogeo_s2
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --error=/scratch/yp2841/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=18:00:00
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=h200_tandon
#SBATCH --gres=gpu:h200:4
#SBATCH --export=NONE

set -euo pipefail

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
GEO_ROOT=/scratch/yp2841/geometry-vla
CONFIG_NAME=pi0_libero_capacity_matched_nogeom_4suite_stage2
EXP_NAME=capacity_matched_nogeom_4suite_stage2_637_h200_4gpu_b32_30k_20260806
STAGE1_CKPT="${REPO_ROOT}/checkpoints/pi0_libero_capacity_matched_nogeom_4suite_stage1/capacity_matched_nogeom_4suite_stage1_637_h200_4gpu_b32_5k_20260806/5000"
TASK_TMP_ROOT="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_capnogeo_s2_${SLURM_JOB_ID}"

[[ -f "${STAGE1_CKPT}/model.safetensors" ]] || {
  echo "Missing completed Stage-1 checkpoint: ${STAGE1_CKPT}" >&2
  exit 1
}

export TMPDIR="${TASK_TMP_ROOT}/tmp"
export XDG_CACHE_HOME="${TASK_TMP_ROOT}/xdg_cache"
export XDG_CONFIG_HOME="${TASK_TMP_ROOT}/xdg_config"
export XDG_STATE_HOME="${TASK_TMP_ROOT}/xdg_state"
export HF_HOME="${GEO_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_LEROBOT_HOME=/scratch/yp2841/cache/lerobot
export OPENPI_DATA_HOME="${GEO_ROOT}/.cache/openpi"
export TORCH_HOME="${GEO_ROOT}/.cache/torch"
export PIP_CACHE_DIR="${GEO_ROOT}/.cache/pip"
export WANDB_DIR="${TASK_TMP_ROOT}/wandb"
export WANDB_CACHE_DIR="${TASK_TMP_ROOT}/wandb_cache"
export WANDB_CONFIG_DIR="${TASK_TMP_ROOT}/wandb_config"
export WANDB_DATA_DIR="${TASK_TMP_ROOT}/wandb_data"
export WANDB_ENTITY=yue-robotics
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export TRANSFORMERS_NO_TF=1

mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_STATE_HOME}" \
  "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${WANDB_DATA_DIR}"

cd "${REPO_ROOT}"
source scripts/env/activate_env.sh
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || { echo "Missing Python environment: ${PYTHON_BIN}" >&2; exit 1; }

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

srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  --cpu-bind=none --kill-on-bad-exit=1 \
  "${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  scripts/train_pytorch.py "${CONFIG_NAME}" \
  --exp-name="${EXP_NAME}" \
  --project-name=g3vla_libero_rebuttal \
  --checkpoint-base-dir="${REPO_ROOT}/checkpoints" \
  --batch-size=32 \
  --num-workers=16 \
  --num-train-steps=30000 \
  --save-interval=5000 \
  --keep-period=30000 \
  --overwrite \
  --pytorch_weight_path="${STAGE1_CKPT}" \
  --data.repo_id=glbreeze/libero_cam_v2 \
  --data.assets.assets_dir="${OPENPI_PI0_LIBERO_NORM_DIR}" \
  --data.assets.asset_id=glbreeze/libero_cam_v2 \
  --wandb-enabled
