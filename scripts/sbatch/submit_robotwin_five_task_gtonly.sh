#!/bin/bash
# Submit the cost-efficient five-task RoboTwin comparison selected for the
# rebuttal: paired local pi0 baseline vs. G3VLA GT-only, Easy + Hard, 100 trials.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
TAG=${TAG:-five_20260801}

TRAIN_ACCOUNT=${TRAIN_ACCOUNT:-torch_pr_676_tandon_advanced}
TRAIN_PARTITIONS=${TRAIN_PARTITIONS:-a100_tandon,h100_tandon,h200_tandon}
TRAIN_GRES=${TRAIN_GRES:-gpu:4}
EVAL_ACCOUNT=${EVAL_ACCOUNT:-torch_pr_676_general}
EVAL_PARTITION=${EVAL_PARTITION:-l40s_public}
EVAL_GRES=${EVAL_GRES:-gpu:l40s:1}
WANDB_PROJECT=${WANDB_PROJECT:-g3vla_robotwin_rebuttal}

BASELINE_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_baseline_l40s.sbatch
STAGE1_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_s1_gtonly_any_4gpu.sbatch
STAGE2_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_s2_gtonly_any_4gpu.sbatch
EVAL_SCRIPT=${REPO_ROOT}/scripts/sbatch/infer_robotwin_handover_block_l40s.sbatch

mkdir -p /scratch/${USER}/slurm

declare -A SHORT=(
  [beat_block_hammer]=beat
  [handover_block]=hand
  [lift_pot]=lift
  [place_container_plate]=place
  [stack_bowls_two]=bowls
)

NEW_TASKS=(beat_block_hammer lift_pot place_container_plate stack_bowls_two)
declare -A BASELINE_JOBS=()
declare -A STAGE1_JOBS=()
declare -A STAGE2_JOBS=()

submit_job() {
  local result
  result=$(sbatch --parsable "$@")
  printf '%s' "${result%%;*}"
}

for task in "${NEW_TASKS[@]}"; do
  short=${SHORT[$task]}
  repo_id="robotwin/${task}_demo_clean_camaware_50"
  slug=${repo_id//\//_}
  gt_root="${GEO_ROOT}/.cache/openpi/gt_point_targets_224/${slug}"
  baseline_exp="baseline_${task}_${TAG}"
  s1_exp="stage1_${task}_gtonly_${TAG}"
  s2_exp="stage2_${task}_gtonly_${TAG}"

  for cam in agent wrist right_wrist; do
    count=$(find "${gt_root}/${cam}" -maxdepth 1 -type f -name 'episode_*.npz' 2>/dev/null | wc -l)
    if [[ "${count}" -ne 50 ]]; then
      echo "Missing complete scratch GT cache for ${task}/${cam}; found ${count}/50 episodes." >&2
      echo "Stage archive artifacts through scripts/stage_robotwin_five_task_from_archive_dtn.sh first." >&2
      exit 1
    fi
  done

  baseline_job=$(submit_job \
    --job-name="rt5_b_${short}" \
    --account="${TRAIN_ACCOUNT}" \
    --partition="${TRAIN_PARTITIONS}" \
    --gres="${TRAIN_GRES}" \
    --output="/scratch/${USER}/slurm/%x-%j.out" \
    --error="/scratch/${USER}/slurm/%x-%j.err" \
    --export="ALL,TASK=${task},EXP_NAME=${baseline_exp},BATCH_SIZE=32,NUM_WORKERS=16,SAVE_INTERVAL=5000,KEEP_PERIOD=30000,WANDB_PROJECT=${WANDB_PROJECT}" \
    "${BASELINE_SCRIPT}")

  s1_job=$(submit_job \
    --job-name="rt5_s1_${short}" \
    --account="${TRAIN_ACCOUNT}" \
    --partition="${TRAIN_PARTITIONS}" \
    --gres="${TRAIN_GRES}" \
    --output="/scratch/${USER}/slurm/%x-%j.out" \
    --error="/scratch/${USER}/slurm/%x-%j.err" \
    --export="ALL,REPO_ID=${repo_id},GT_ROOT=${gt_root},EXP_NAME=${s1_exp},BATCH_SIZE=32,NUM_WORKERS=16,SAVE_INTERVAL=1000,KEEP_PERIOD=5000,WANDB_PROJECT=${WANDB_PROJECT}" \
    "${STAGE1_SCRIPT}")

  s1_ckpt="${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly/${s1_exp}/5000"
  s2_job=$(submit_job \
    --job-name="rt5_s2_${short}" \
    --account="${TRAIN_ACCOUNT}" \
    --partition="${TRAIN_PARTITIONS}" \
    --gres="${TRAIN_GRES}" \
    --dependency="afterok:${s1_job}" \
    --output="/scratch/${USER}/slurm/%x-%j.out" \
    --error="/scratch/${USER}/slurm/%x-%j.err" \
    --export="ALL,REPO_ID=${repo_id},GT_ROOT=${gt_root},S1_EXP_NAME=${s1_exp},S1_CKPT=${s1_ckpt},EXP_NAME=${s2_exp},BATCH_SIZE=64,NUM_WORKERS=16,SAVE_INTERVAL=5000,KEEP_PERIOD=30000,WANDB_PROJECT=${WANDB_PROJECT}" \
    "${STAGE2_SCRIPT}")

  BASELINE_JOBS[$task]=${baseline_job}
  STAGE1_JOBS[$task]=${s1_job}
  STAGE2_JOBS[$task]=${s2_job}
  echo "TRAIN task=${task} baseline=${baseline_job} s1=${s1_job} s2=${s2_job}"
done

submit_eval() {
  local task=$1
  local method=$2
  local setting=$3
  local dependency=$4
  local config_name=$5
  local exp_name=$6
  local checkpoint_dir=$7
  local task_config job_name job_id

  case "${setting}" in
    easy) task_config=demo_clean_camaware_infer ;;
    hard) task_config=demo_randomized_infer ;;
    *) echo "Unknown setting: ${setting}" >&2; return 1 ;;
  esac

  job_name="rt5_e_${SHORT[$task]}_${method}_${setting}"
  args=(
    --job-name="${job_name}"
    --account="${EVAL_ACCOUNT}"
    --partition="${EVAL_PARTITION}"
    --gres="${EVAL_GRES}"
    --output="/scratch/${USER}/slurm/%x-%j.out"
    --error="/scratch/${USER}/slurm/%x-%j.err"
    --export="ALL,TASK=${task},TASK_CONFIG=${task_config},ASSET_TASK_CONFIG=demo_clean_camaware,CONFIG_NAME=${config_name},EXP_NAME=${exp_name},CHECKPOINT_STEP=30000,CHECKPOINT_DIR=${checkpoint_dir},SEED=0,INSTRUCTION_TYPE=unseen,PI0_STEP=50,CKPT_SETTING=${TAG}_${method}_${setting}_seed0"
  )
  if [[ -n "${dependency}" ]]; then
    args+=(--dependency="afterok:${dependency}")
  fi
  job_id=$(submit_job "${args[@]}" "${EVAL_SCRIPT}")
  echo "EVAL task=${task} method=${method} setting=${setting} seed=0 job=${job_id}"
}

for task in "${NEW_TASKS[@]}"; do
  baseline_exp="baseline_${task}_${TAG}"
  s2_exp="stage2_${task}_gtonly_${TAG}"
  baseline_ckpt="${REPO_ROOT}/checkpoints/pi0_robotwin_cam_baseline/${baseline_exp}/30000"
  s2_ckpt="${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly/${s2_exp}/30000"
  for setting in easy hard; do
    submit_eval "${task}" base "${setting}" "${BASELINE_JOBS[$task]}" \
      pi0_robotwin_cam_baseline "${baseline_exp}" "${baseline_ckpt}"
    submit_eval "${task}" gt "${setting}" "${STAGE2_JOBS[$task]}" \
      pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly "${s2_exp}" "${s2_ckpt}"
  done
done

# Reuse the existing 100-trial Easy results and scratch-staged 30k checkpoints
# for handover_block; only the missing randomized (Hard) comparison is submitted.
handover_base_exp=baseline_handover_block_natfix_prio_20260511
handover_gt_exp=stage2_handover_block_gtonly_fgfg_ha2_20260516
handover_base_ckpt="${REPO_ROOT}/checkpoints/pi0_robotwin_cam_baseline/${handover_base_exp}/30000"
handover_gt_ckpt="${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly/${handover_gt_exp}/30000"
handover_asset=robotwin/handover_block_demo_clean_camaware_50
for ckpt in "${handover_base_ckpt}" "${handover_gt_ckpt}"; do
  [[ -f "${ckpt}/model.safetensors" && -f "${ckpt}/assets/${handover_asset}/norm_stats.json" ]] || {
    echo "Missing scratch-staged handover checkpoint: ${ckpt}" >&2
    echo "Stage archive artifacts through scripts/stage_robotwin_five_task_from_archive_dtn.sh first." >&2
    exit 1
  }
done
submit_eval handover_block base hard "" pi0_robotwin_cam_baseline "${handover_base_exp}" "${handover_base_ckpt}"
submit_eval handover_block gt hard "" pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly "${handover_gt_exp}" "${handover_gt_ckpt}"

echo "Submitted five-task RoboTwin chain. handover_block Easy reuses existing 100-trial results."
