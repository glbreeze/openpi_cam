#!/bin/bash
#SBATCH --job-name=pi05_4s_gt_s2_r384
#SBATCH --output=/scratch/yp2841/geometry-vla/openpi_cam/log/pi0_libero_object_ft/slurm-%j.out
#SBATCH --error=/scratch/yp2841/geometry-vla/openpi_cam/log/pi0_libero_object_ft/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G
#SBATCH --time=16:00:00
#SBATCH --account=torch_pr_769_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --gres=gpu:4
#SBATCH --export=ALL

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
SCRATCH_CKPT_BASE=/scratch/yp2841/geometry-vla/openpi_cam/checkpoints

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/scratch/yp2841/cache/lerobot}"
export USE_CAM=true
export CONFIG_NAME=pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_gtonly
export TRAIN_RECIPE=single_stage
export RESUME=true
export WANDB_ENABLED=true
export WANDB_PROJECT=pi0_libero_cam
export WANDB_ENTITY=NYU-robotics
export NUM_GPUS=4
export NUM_WORKERS=16
export BATCH_SIZE=32
export NUM_TRAIN_STEPS=30000
export SAVE_INTERVAL=1000
export KEEP_PERIOD=5000

export DATASET_REPO_ID=glbreeze/libero_cam_v2
export NORM_ASSET_ID=glbreeze/libero_cam_v2
export GT_POINT_TARGETS_ROOT_OVERRIDE=/scratch/yp2841/geometry-vla/.cache/openpi/gt_point_targets_224/libero_cam_v2_aligned
export EXP_NAME=pi05_libero_cam_v2_prope_ray_view_distill_fullres_4suite_stage2_gtonly_769_any_4gpu_b32_30k
export CHECKPOINT_BASE_DIR="${CHECKPOINT_BASE_DIR:-${SCRATCH_CKPT_BASE}}"
export PYTORCH_WEIGHT_PATH_OVERRIDE="${PYTORCH_WEIGHT_PATH_OVERRIDE:-${SCRATCH_CKPT_BASE}/pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_gtonly/pi05_libero_cam_v2_prope_ray_view_distill_fullres_4suite_stage2_gtonly_769_any_4gpu_b32_30k/16000}"

exec bash "${REPO_ROOT}/scripts/sbatch/train_pi0_libero_object_ft.sbatch"
