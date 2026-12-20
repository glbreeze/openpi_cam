#!/bin/bash
# Submit the five-task joint RoboTwin baseline and GT-only G3VLA comparison.
# The five cam-aware LeRobot repos are merged with video symlinks, so the joint
# view adds only rewritten parquet/metadata rather than a second video copy.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
STAGE_JOB_ID=${STAGE_JOB_ID:-}
JOINT_REPO_ID=${JOINT_REPO_ID:-robotwin/rebuttal_five_camaware_250}
JOINT_SLUG=${JOINT_REPO_ID//\//_}
TAG=${TAG:-joint5_20260802}
BASELINE_EXP_NAME=${BASELINE_EXP_NAME:-baseline_rebuttal_five_joint_20260802}
S1_EXP_NAME=${S1_EXP_NAME:-stage1_rebuttal_five_joint_gtonly_20260802}
S2_EXP_NAME=${S2_EXP_NAME:-stage2_rebuttal_five_joint_gtonly_20260802}
WANDB_PROJECT=${WANDB_PROJECT:-g3vla_robotwin_rebuttal}
REBUILD_JOINT_DATA=${REBUILD_JOINT_DATA:-false}

MERGE_SCRIPT=${REPO_ROOT}/scripts/sbatch/merge_robotwin_subset_cpu.sbatch
NORM_SCRIPT=${REPO_ROOT}/scripts/sbatch/compute_norm_stats_robotwin.sbatch
BASELINE_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_baseline_l40s.sbatch
S1_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_s1_gtonly_any_4gpu.sbatch
S2_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_s2_gtonly_any_4gpu.sbatch
EVAL_SCRIPT=${REPO_ROOT}/scripts/sbatch/eval_robotwin_joint5_array_l40s.sbatch

TASKS=(beat_block_hammer handover_block lift_pot place_container_plate stack_bowls_two)
OUTPUT_REPO=${GEO_ROOT}/${JOINT_REPO_ID}
OUTPUT_GT=${GEO_ROOT}/.cache/openpi/gt_point_targets_224/${JOINT_SLUG}

mkdir -p "/scratch/${USER}/slurm"

for job_name in rtj5_merge rtj5_norm rtj5_base rtj5_s1 rtj5_s2 rtj5_eval; do
  active_job=$(squeue -h -u "${USER}" -n "${job_name}" -o '%A' | head -n 1)
  if [[ -n "${active_job}" ]]; then
    echo "Refusing duplicate submission: ${job_name} is already active as ${active_job}." >&2
    exit 1
  fi
done

if [[ "${REBUILD_JOINT_DATA}" != "true" ]]; then
  for path in "${OUTPUT_REPO}" "${OUTPUT_GT}"; do
    if [[ -e "${path}" ]]; then
      echo "Refusing to overwrite existing joint-five artifact: ${path}" >&2
      exit 1
    fi
  done
fi

for path in \
  "${REPO_ROOT}/checkpoints/pi0_robotwin_cam_baseline/${BASELINE_EXP_NAME}" \
  "${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly/${S1_EXP_NAME}" \
  "${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly/${S2_EXP_NAME}"; do
  if [[ -e "${path}" ]]; then
    echo "Refusing to overwrite existing joint-five artifact: ${path}" >&2
    exit 1
  fi
done

stage_dependency=()
if [[ -n "${STAGE_JOB_ID}" ]]; then
  stage_dependency+=(--dependency="afterok:${STAGE_JOB_ID}")
else
  handover_gt=${GEO_ROOT}/.cache/openpi/gt_point_targets_224/robotwin_handover_block_demo_clean_camaware_50
  for cam in agent wrist right_wrist; do
    count=$(find "${handover_gt}/${cam}" -maxdepth 1 -type f -name 'episode_*.npz' 2>/dev/null | wc -l)
    if [[ "${count}" -ne 50 ]]; then
      echo "Handover GT cache is not staged (${cam}: ${count}/50); set STAGE_JOB_ID or run the DTN staging script." >&2
      exit 1
    fi
  done
fi

submit_job() {
  local result
  if ! result=$(sbatch --parsable "$@"); then
    return 1
  fi
  result=${result%%;*}
  [[ -n "${result}" ]] || {
    echo "sbatch returned no job ID." >&2
    return 1
  }
  printf '%s' "${result}"
}

merge_export="ALL,REPO_ROOT=${REPO_ROOT},GEO_ROOT=${GEO_ROOT},OUT_REPO_ID=${JOINT_REPO_ID},INPUT_COUNT=5"
for idx in "${!TASKS[@]}"; do
  task=${TASKS[$idx]}
  n=$((idx + 1))
  repo="${GEO_ROOT}/robotwin/${task}_demo_clean_camaware_50"
  gt="${GEO_ROOT}/.cache/openpi/gt_point_targets_224/robotwin_${task}_demo_clean_camaware_50"
  merge_export+=",INPUT_REPO_${n}=${repo},INPUT_GT_${n}=${gt}"
done

merge_job=$(submit_job \
  --job-name=rtj5_merge \
  --account=torch_pr_637_general \
  --partition=cs \
  --cpus-per-task=8 \
  --mem=96G \
  --time=02:00:00 \
  "${stage_dependency[@]}" \
  --output="/scratch/${USER}/slurm/%x-%j.out" \
  --error="/scratch/${USER}/slurm/%x-%j.err" \
  --export="${merge_export}" \
  "${MERGE_SCRIPT}")
echo "MERGE ${merge_job}"

norm_job=$(submit_job \
  --job-name=rtj5_norm \
  --account=torch_pr_637_general \
  --partition=cs \
  --cpus-per-task=8 \
  --mem=64G \
  --time=04:00:00 \
  --dependency="afterok:${merge_job}" \
  --output="/scratch/${USER}/slurm/%x-%j.out" \
  --error="/scratch/${USER}/slurm/%x-%j.err" \
  --export="ALL,REPO_ROOT=${REPO_ROOT},GEO_ROOT=${GEO_ROOT},CONFIG_NAME=pi0_robotwin_cam_baseline,REPO_ID=${JOINT_REPO_ID},MAX_FRAMES=50000,BATCH_SIZE=32" \
  "${NORM_SCRIPT}")
echo "NORM ${norm_job}"

baseline_job=$(submit_job \
  --job-name=rtj5_base \
  --account=torch_pr_637_general \
  --partition=l40s_public \
  --gres=gpu:l40s:2 \
  --cpus-per-task=32 \
  --mem=256G \
  --time=36:00:00 \
  --dependency="afterok:${norm_job}" \
  --output="/scratch/${USER}/slurm/%x-%j.out" \
  --error="/scratch/${USER}/slurm/%x-%j.err" \
  --export="ALL,TASK=joint5,REPO_ID=${JOINT_REPO_ID},EXP_NAME=${BASELINE_EXP_NAME},BATCH_SIZE=32,OPENPI_MICRO_BATCH_SIZE=16,NUM_WORKERS=16,SAVE_INTERVAL=5000,KEEP_PERIOD=30000,WANDB_PROJECT=${WANDB_PROJECT}" \
  "${BASELINE_SCRIPT}")
echo "BASELINE ${baseline_job}"

s1_job=$(submit_job \
  --job-name=rtj5_s1 \
  --account=torch_pr_1058_general \
  --partition=h200_public \
  --gres=gpu:h200:2 \
  --cpus-per-task=32 \
  --mem=256G \
  --time=06:00:00 \
  --dependency="afterok:${norm_job}" \
  --output="/scratch/${USER}/slurm/%x-%j.out" \
  --error="/scratch/${USER}/slurm/%x-%j.err" \
  --export="ALL,REPO_ID=${JOINT_REPO_ID},GT_ROOT=${OUTPUT_GT},EXP_NAME=${S1_EXP_NAME},BATCH_SIZE=32,OPENPI_MICRO_BATCH_SIZE=16,NUM_WORKERS=16,SAVE_INTERVAL=1000,KEEP_PERIOD=5000,WANDB_PROJECT=${WANDB_PROJECT}" \
  "${S1_SCRIPT}")
echo "STAGE1 ${s1_job}"

s1_ckpt=${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly/${S1_EXP_NAME}/5000
s2_job=$(submit_job \
  --job-name=rtj5_s2 \
  --account=torch_pr_1058_general \
  --partition=h200_public \
  --gres=gpu:h200:2 \
  --cpus-per-task=32 \
  --mem=256G \
  --time=24:00:00 \
  --dependency="afterok:${s1_job}" \
  --output="/scratch/${USER}/slurm/%x-%j.out" \
  --error="/scratch/${USER}/slurm/%x-%j.err" \
  --export="ALL,REPO_ID=${JOINT_REPO_ID},GT_ROOT=${OUTPUT_GT},S1_EXP_NAME=${S1_EXP_NAME},S1_CKPT=${s1_ckpt},EXP_NAME=${S2_EXP_NAME},BATCH_SIZE=64,OPENPI_MICRO_BATCH_SIZE=16,NUM_WORKERS=16,SAVE_INTERVAL=5000,KEEP_PERIOD=30000,WANDB_PROJECT=${WANDB_PROJECT}" \
  "${S2_SCRIPT}")
echo "STAGE2 ${s2_job}"

eval_job=$(submit_job \
  --job-name=rtj5_eval \
  --account=torch_pr_676_general \
  --partition=l40s_public \
  --gres=gpu:l40s:1 \
  --cpus-per-task=8 \
  --mem=96G \
  --time=12:00:00 \
  --array=0-19%4 \
  --dependency="afterok:${baseline_job}:${s2_job}" \
  --output="/scratch/${USER}/slurm/%x-%A_%a.out" \
  --error="/scratch/${USER}/slurm/%x-%A_%a.err" \
  --export="ALL,REPO_ROOT=${REPO_ROOT},JOINT_REPO_ID=${JOINT_REPO_ID},BASELINE_EXP_NAME=${BASELINE_EXP_NAME},GT_EXP_NAME=${S2_EXP_NAME},TAG=${TAG}" \
  "${EVAL_SCRIPT}")
echo "EVAL_ARRAY ${eval_job}"

echo "Joint-five chain: stage=${STAGE_JOB_ID:-pre_staged} merge=${merge_job} norm=${norm_job} baseline=${baseline_job} s1=${s1_job} s2=${s2_job} eval=${eval_job}"
