#!/bin/bash
#SBATCH --job-name=pi05_4s_ema_smoke
#SBATCH --output=/scratch/yp2841/geometry-vla/openpi_cam/log/pi0_libero_object_ft/slurm-%j.out
#SBATCH --error=/scratch/yp2841/geometry-vla/openpi_cam/log/pi0_libero_object_ft/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_676_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --export=ALL

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}

CONFIG_NAME=pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_officialhp
SOURCE_EXP_NAME=pi05_libero_cam_v2_prope_ray_view_distill_fullres_4suite_stage2_officialhp_676pri_a100_4gpu_b256_accum64_30k_from769h200s1
SOURCE_STEP=30000
EMA_EXP_NAME=pi05_libero_cam_v2_prope_ray_view_distill_fullres_4suite_stage2_officialhp_ema_smoke_676pri_a100_1gpu_b256_accum16_30100_from30k

SOURCE_STEP_DIR="${REPO_ROOT}/checkpoints/${CONFIG_NAME}/${SOURCE_EXP_NAME}/${SOURCE_STEP}"
EMA_EXP_DIR="${REPO_ROOT}/checkpoints/${CONFIG_NAME}/${EMA_EXP_NAME}"
EMA_SEED_STEP_DIR="${EMA_EXP_DIR}/${SOURCE_STEP}"

if [[ ! -f "${SOURCE_STEP_DIR}/model.safetensors" || ! -f "${SOURCE_STEP_DIR}/optimizer.pt" ]]; then
  echo "Missing source checkpoint at ${SOURCE_STEP_DIR}" >&2
  exit 1
fi

if [[ ! -d "${EMA_SEED_STEP_DIR}" ]]; then
  mkdir -p "${EMA_EXP_DIR}"
  cp -al "${SOURCE_STEP_DIR}" "${EMA_SEED_STEP_DIR}"
fi

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/scratch/yp2841/cache/lerobot}"
export USE_CAM=true
export CONFIG_NAME="${CONFIG_NAME}"
export TRAIN_RECIPE=single_stage
export RESUME=true
export WANDB_ENABLED=false
export WANDB_PROJECT=pi0_libero_cam
export WANDB_ENTITY=NYU-robotics
export NUM_GPUS=1
export NUM_WORKERS=12
export BATCH_SIZE=256
export OPENPI_MICRO_BATCH_SIZE=16
export NUM_TRAIN_STEPS=30100
export SAVE_INTERVAL=100
export KEEP_PERIOD=100

export DATASET_REPO_ID=glbreeze/libero_cam_v2
export NORM_ASSET_ID=glbreeze/libero_cam_v2
export PI3X_TARGETS_ROOT_OVERRIDE=/scratch/yp2841/geometry-vla/.cache/openpi/pi3x_targets_224/libero_cam_v2
export EXP_NAME="${EMA_EXP_NAME}"
export PYTORCH_WEIGHT_PATH_OVERRIDE="${SOURCE_STEP_DIR}"

exec bash "${REPO_ROOT}/scripts/sbatch/train_pi0_libero_object_ft.sbatch"
