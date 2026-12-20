#!/bin/bash
#SBATCH --job-name=rtj5_eval
#SBATCH --output=/scratch/yp2841/slurm/%x-%A_%a.out
#SBATCH --error=/scratch/yp2841/slurm/%x-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --account=torch_pr_676_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --array=0-19%4

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
JOINT_REPO_ID=${JOINT_REPO_ID:-robotwin/rebuttal_five_camaware_250}
BASELINE_EXP_NAME=${BASELINE_EXP_NAME:-baseline_rebuttal_five_joint_20260802}
GT_EXP_NAME=${GT_EXP_NAME:-stage2_rebuttal_five_joint_gtonly_20260802}
TAG=${TAG:-joint5_20260802}
EVAL_SCRIPT=${EVAL_SCRIPT:-${REPO_ROOT}/scripts/sbatch/infer_robotwin_handover_block_l40s.sbatch}

TASKS=(beat_block_hammer handover_block lift_pot place_container_plate stack_bowls_two)
array_id=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
if (( array_id < 0 || array_id >= 20 )); then
  echo "Invalid array index: ${array_id}" >&2
  exit 1
fi

task=${TASKS[$((array_id / 4))]}
case $((array_id % 4)) in
  0) method=base; setting=easy ;;
  1) method=gt; setting=easy ;;
  2) method=base; setting=hard ;;
  3) method=gt; setting=hard ;;
esac

case "${setting}" in
  easy) task_config=demo_clean_camaware_infer ;;
  hard) task_config=demo_randomized_infer ;;
esac

case "${method}" in
  base)
    config_name=pi0_robotwin_cam_baseline
    exp_name=${BASELINE_EXP_NAME}
    ;;
  gt)
    config_name=pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly
    exp_name=${GT_EXP_NAME}
    ;;
esac

export TASK=${task}
export TASK_CONFIG=${task_config}
export ASSET_TASK_CONFIG=demo_clean_camaware
export ASSET_ID=${JOINT_REPO_ID}
export CONFIG_NAME=${config_name}
export EXP_NAME=${exp_name}
export CHECKPOINT_STEP=30000
export CHECKPOINT_DIR=${REPO_ROOT}/checkpoints/${config_name}/${exp_name}/30000
export SEED=0
export INSTRUCTION_TYPE=unseen
export PI0_STEP=50
export CKPT_SETTING=${TAG}_${method}_${setting}_seed0

echo "Joint-five eval index=${array_id} task=${task} method=${method} setting=${setting}"
exec bash "${EVAL_SCRIPT}"
