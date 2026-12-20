#!/bin/bash
#SBATCH --job-name=pi05_robotwin_s2_gt
#SBATCH --output=/scratch/yp2841/geometry-vla/openpi_cam/log/pi05_robotwin_s2_gtonly/slurm-%j.out
#SBATCH --error=/scratch/yp2841/geometry-vla/openpi_cam/log/pi05_robotwin_s2_gtonly/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=18:00:00
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --gres=gpu:4
#SBATCH --export=ALL

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
REPO_ID=${REPO_ID:-robotwin/open_laptop_stack_bowls_two_demo_clean_camaware_100}
SLUG=${REPO_ID//\//_}
EXP_SLUG=${SLUG#robotwin_}
CONFIG_NAME=${CONFIG_NAME:-pi05_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly}
S1_CONFIG_NAME=${S1_CONFIG_NAME:-pi05_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly}
S1_EXP_NAME=${S1_EXP_NAME:-pi05_stage1_${EXP_SLUG}_gtonly_20260528}
EXP_NAME=${EXP_NAME:-pi05_stage2_${EXP_SLUG}_gtonly_20260528}
GT_ROOT=${GT_ROOT:-${GEO_ROOT}/.cache/openpi/gt_point_targets_224/${SLUG}}
S1_CKPT=${S1_CKPT:-${REPO_ROOT}/checkpoints/${S1_CONFIG_NAME}/${S1_EXP_NAME}/5000}

if [[ ! -d "${S1_CKPT}" ]]; then
  echo "ERROR: Stage 1 checkpoint not found at ${S1_CKPT}" >&2
  exit 1
fi

mkdir -p "${GEO_ROOT}/openpi_cam/log/pi05_robotwin_s2_gtonly"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/env/activate_env.sh"

export HF_LEROBOT_HOME=${GEO_ROOT}
export OPENPI_PI0_BASE_DIR=${GEO_ROOT}/pi05_base
export OPENPI_CACHE_DIR=${GEO_ROOT}/.cache/openpi
export OPENPI_DATA_HOME=${OPENPI_CACHE_DIR}
export XDG_CACHE_HOME=${GEO_ROOT}/.cache/xdg
export UV_CACHE_DIR=${GEO_ROOT}/.cache/uv
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=${WANDB_PROJECT:-pi0_robotwin_cam}
export WANDB_ENTITY=${WANDB_ENTITY:-NYU-robotics}
export WANDB_API_KEY_OVERRIDE=${WANDB_API_KEY_OVERRIDE:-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}
export WANDB_API_KEY="${WANDB_API_KEY_OVERRIDE}"
export WANDB_DIR=${WANDB_DIR:-${GEO_ROOT}/openpi_cam/log/wandb}
mkdir -p "${WANDB_DIR}" "${XDG_CACHE_HOME}" "${UV_CACHE_DIR}"

echo "===== ROBOTWIN PI0.5 STAGE 2 (GT-only) ====="
echo "config  : ${CONFIG_NAME}"
echo "repo_id : ${REPO_ID}"
echo "gt_root : ${GT_ROOT}"
echo "s1_ckpt : ${S1_CKPT}"
echo "exp_name: ${EXP_NAME}"
echo "n gpus  : ${SLURM_GPUS_ON_NODE:-4}"
hostname
python -V
date

EXTRA_ARGS=()
if [[ "${RESUME:-false}" == "true" ]]; then
  EXTRA_ARGS+=(--resume)
fi

uv run torchrun --standalone --nnodes=1 --nproc_per_node=${SLURM_GPUS_ON_NODE:-4} \
  scripts/train_pytorch.py \
  "${CONFIG_NAME}" \
  --exp_name="${EXP_NAME}" \
  --batch_size="${BATCH_SIZE:-32}" \
  --num_workers="${NUM_WORKERS:-16}" \
  --num_train_steps="${NUM_TRAIN_STEPS:-30000}" \
  --save_interval="${SAVE_INTERVAL:-2000}" \
  --keep_period="${KEEP_PERIOD:-10000}" \
  --pytorch_weight_path="${S1_CKPT}" \
  --data.repo_id "${REPO_ID}" \
  --data.assets.assets_dir "${GEO_ROOT}/pi0_libero" \
  --data.assets.asset_id "${REPO_ID}" \
  --data.gt_point_targets_root "${GT_ROOT}" \
  "${EXTRA_ARGS[@]}"
