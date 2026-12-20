#!/bin/bash
#SBATCH --job-name=pi0_robotwin_baseline
#SBATCH --output=/scratch/yp2841/geometry-vla/openpi_cam/log/pi0_robotwin_baseline/slurm-%j.out
#SBATCH --error=/scratch/yp2841/geometry-vla/openpi_cam/log/pi0_robotwin_baseline/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=18:00:00
#SBATCH --account=torch_pr_676_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:4
#SBATCH --export=ALL
#
# RoboTwin cam-aware baseline for A/B against the geometry distillation recipe.
# Uses the same task/data/base init/action schedule as Stage 2, but no PRoPE,
# no ray encoder, no cross-view fusion, no aux point head, and no extrinsics.

set -euo pipefail
TASK=${TASK:-handover_block}

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
TASK_CONFIG=${TASK_CONFIG:-demo_clean_camaware}
REPO_ID=${REPO_ID:-robotwin/${TASK}_${TASK_CONFIG}_50}
# Keep the default away from older baseline_${TASK} checkpoints, which were
# trained before the RoboTwin adapt_to_pi=False fix.
EXP_NAME=${EXP_NAME:-baseline_${TASK}_adaptfix}

mkdir -p ${GEO_ROOT}/openpi_cam/log/pi0_robotwin_baseline
cd ${REPO_ROOT}
source ${REPO_ROOT}/scripts/env/activate_env.sh

export HF_LEROBOT_HOME=${GEO_ROOT}
export OPENPI_PI0_BASE_DIR=${GEO_ROOT}/pi0_base
export OPENPI_CACHE_DIR=${GEO_ROOT}/.cache/openpi
export OPENPI_DATA_HOME=${OPENPI_CACHE_DIR}
export TMPDIR=${TMPDIR:-${GEO_ROOT}/tmp/${SLURM_JOB_NAME:-robotwin_baseline}_${SLURM_JOB_ID:-$$}}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-${GEO_ROOT}/.cache/xdg}
export XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-${GEO_ROOT}/.config}
export XDG_STATE_HOME=${XDG_STATE_HOME:-${GEO_ROOT}/.local/state}
export HF_HOME=${HF_HOME:-${GEO_ROOT}/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-${GEO_ROOT}/.cache/torch}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-${GEO_ROOT}/.cache/pip}
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=${WANDB_PROJECT:-pi0_robotwin_cam}
export WANDB_ENTITY=${WANDB_ENTITY:-yue-robotics}
export WANDB_DIR=${WANDB_DIR:-${GEO_ROOT}/openpi_cam/log/wandb}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-${GEO_ROOT}/.cache/wandb}
export WANDB_CONFIG_DIR=${WANDB_CONFIG_DIR:-${GEO_ROOT}/.config/wandb}
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-${GEO_ROOT}/.local/share/wandb}
mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_STATE_HOME}" \
    "${HF_HOME}" "${TORCH_HOME}" "${PIP_CACHE_DIR}" "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${WANDB_DATA_DIR}"

echo "===== ROBOTWIN BASELINE ====="
echo "task         : ${TASK}"
echo "config       : pi0_robotwin_cam_baseline"
echo "repo_id      : ${REPO_ID}"
echo "exp_name     : ${EXP_NAME}"
echo "adapt_to_pi  : false (LeRobotRobotwinCamDataConfig default)"
echo "n gpus       : ${SLURM_GPUS_ON_NODE:-4}"
hostname; python -V; date

EXTRA_ARGS=()
if [[ "${RESUME:-false}" == "true" ]]; then
    EXTRA_ARGS+=(--resume)
fi

# Load the user credential only inside the W&B-enabled batch job and only
# immediately before launching training. Never place the key in this script.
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
[[ -n "${WANDB_API_KEY:-}" ]] || {
    echo "W&B credential file did not set WANDB_API_KEY." >&2
    exit 1
}

uv run torchrun --standalone --nnodes=1 --nproc_per_node=${SLURM_GPUS_ON_NODE:-4} \
    scripts/train_pytorch.py \
    pi0_robotwin_cam_baseline \
    --exp_name=${EXP_NAME} \
    --batch_size=${BATCH_SIZE:-32} \
    --num_workers=${NUM_WORKERS:-4} \
    --num_train_steps=${NUM_TRAIN_STEPS:-30000} \
    --save_interval=${SAVE_INTERVAL:-2000} \
    --keep_period=${KEEP_PERIOD:-10000} \
    --data.repo_id ${REPO_ID} \
    --data.assets.assets_dir ${GEO_ROOT}/pi0_libero \
    --data.assets.asset_id ${REPO_ID} \
    "${EXTRA_ARGS[@]}"
