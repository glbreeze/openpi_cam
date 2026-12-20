#!/bin/bash
# Reroute the four unfinished RoboTwin rebuttal tasks onto smaller 2-GPU jobs.
# Global batch sizes are unchanged; OPENPI_MICRO_BATCH_SIZE enables gradient
# accumulation in scripts/train_pytorch.py.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
TAG=${TAG:-five_20260801}
WANDB_PROJECT=${WANDB_PROJECT:-g3vla_robotwin_rebuttal}

BASELINE_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_baseline_l40s.sbatch
STAGE1_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_s1_gtonly_any_4gpu.sbatch
STAGE2_SCRIPT=${REPO_ROOT}/scripts/sbatch/train_pi0_robotwin_s2_gtonly_any_4gpu.sbatch
EVAL_SCRIPT=${REPO_ROOT}/scripts/sbatch/infer_robotwin_handover_block_l40s.sbatch

mkdir -p "/scratch/${USER}/slurm"

if [[ -n "${REROUTE_TASKS:-}" ]]; then
  read -r -a TASKS <<< "${REROUTE_TASKS}"
else
  TASKS=(beat_block_hammer lift_pot place_container_plate stack_bowls_two)
fi

declare -A SHORT=(
  [beat_block_hammer]=beat
  [lift_pot]=lift
  [place_container_plate]=place
  [stack_bowls_two]=bowls
)

declare -A ACCOUNT=(
  [beat_block_hammer]=torch_pr_637_tandon_priority
  [lift_pot]=torch_pr_676_tandon_priority
  [place_container_plate]=torch_pr_1058_general
  [stack_bowls_two]=torch_pr_1058_general
)

declare -A PARTITION=(
  [beat_block_hammer]=a100_tandon,h100_tandon
  [lift_pot]=a100_tandon,h100_tandon
  [place_container_plate]=h200_public
  [stack_bowls_two]=h200_public
)

declare -A GRES=(
  [beat_block_hammer]=gpu:2
  [lift_pot]=gpu:2
  [place_container_plate]=gpu:h200:2
  [stack_bowls_two]=gpu:h200:2
)

declare -A BASE_TIME=(
  [beat_block_hammer]=30:00:00
  [lift_pot]=30:00:00
  [place_container_plate]=24:00:00
  [stack_bowls_two]=24:00:00
)

declare -A S1_TIME=(
  [beat_block_hammer]=06:00:00
  [lift_pot]=06:00:00
  [place_container_plate]=06:00:00
  [stack_bowls_two]=06:00:00
)

declare -A S2_TIME=(
  [beat_block_hammer]=36:00:00
  [lift_pot]=36:00:00
  [place_container_plate]=24:00:00
  [stack_bowls_two]=24:00:00
)

declare -A BASELINE_JOBS=()
declare -A STAGE1_JOBS=()
declare -A STAGE2_JOBS=()

submit_job() {
  local result
  if ! result=$(sbatch --parsable "$@"); then
    return 1
  fi
  if [[ -z "${result}" ]]; then
    echo "sbatch returned no job ID." >&2
    return 1
  fi
  printf '%s' "${result%%;*}"
}

for task in "${TASKS[@]}"; do
  short=${SHORT[$task]}
  repo_id="robotwin/${task}_demo_clean_camaware_50"
  slug=${repo_id//\//_}
  gt_root="${GEO_ROOT}/.cache/openpi/gt_point_targets_224/${slug}"
  baseline_exp="baseline_${task}_${TAG}"
  s1_exp="stage1_${task}_gtonly_${TAG}"
  s2_exp="stage2_${task}_gtonly_${TAG}"

  for job_name in "rt5f_b_${short}" "rt5f_s1_${short}" "rt5f_s2_${short}"; do
    active_job=$(squeue -h -u "${USER}" -n "${job_name}" -o '%A' | head -n 1)
    if [[ -n "${active_job}" ]]; then
      echo "Refusing duplicate submission: ${job_name} is already active as job ${active_job}." >&2
      exit 1
    fi
  done

  for cam in agent wrist right_wrist; do
    count=$(find "${gt_root}/${cam}" -maxdepth 1 -type f -name 'episode_*.npz' 2>/dev/null | wc -l)
    if [[ "${count}" -ne 50 ]]; then
      echo "Missing complete scratch GT cache for ${task}/${cam}; found ${count}/50." >&2
      exit 1
    fi
  done

  for output_dir in \
    "${REPO_ROOT}/checkpoints/pi0_robotwin_cam_baseline/${baseline_exp}" \
    "${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly/${s1_exp}" \
    "${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly/${s2_exp}"; do
    if [[ -e "${output_dir}" ]]; then
      echo "Refusing to overwrite existing experiment directory: ${output_dir}" >&2
      exit 1
    fi
  done

  common_train=(
    --account="${ACCOUNT[$task]}"
    --partition="${PARTITION[$task]}"
    --gres="${GRES[$task]}"
    --cpus-per-task=32
    --mem=256G
    --output="/scratch/${USER}/slurm/%x-%j.out"
    --error="/scratch/${USER}/slurm/%x-%j.err"
  )

  baseline_job=$(submit_job \
    --job-name="rt5f_b_${short}" \
    "${common_train[@]}" \
    --time="${BASE_TIME[$task]}" \
    --export="ALL,TASK=${task},EXP_NAME=${baseline_exp},BATCH_SIZE=32,OPENPI_MICRO_BATCH_SIZE=16,NUM_WORKERS=16,SAVE_INTERVAL=5000,KEEP_PERIOD=30000,WANDB_PROJECT=${WANDB_PROJECT}" \
    "${BASELINE_SCRIPT}")

  s1_job=$(submit_job \
    --job-name="rt5f_s1_${short}" \
    "${common_train[@]}" \
    --time="${S1_TIME[$task]}" \
    --export="ALL,REPO_ID=${repo_id},GT_ROOT=${gt_root},EXP_NAME=${s1_exp},BATCH_SIZE=32,OPENPI_MICRO_BATCH_SIZE=16,NUM_WORKERS=16,SAVE_INTERVAL=1000,KEEP_PERIOD=5000,WANDB_PROJECT=${WANDB_PROJECT}" \
    "${STAGE1_SCRIPT}")

  s1_ckpt="${REPO_ROOT}/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly/${s1_exp}/5000"
  s2_job=$(submit_job \
    --job-name="rt5f_s2_${short}" \
    "${common_train[@]}" \
    --time="${S2_TIME[$task]}" \
    --dependency="afterok:${s1_job}" \
    --export="ALL,REPO_ID=${repo_id},GT_ROOT=${gt_root},S1_EXP_NAME=${s1_exp},S1_CKPT=${s1_ckpt},EXP_NAME=${s2_exp},BATCH_SIZE=64,OPENPI_MICRO_BATCH_SIZE=16,NUM_WORKERS=16,SAVE_INTERVAL=5000,KEEP_PERIOD=30000,WANDB_PROJECT=${WANDB_PROJECT}" \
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
  local train_job=$4
  local config_name=$5
  local exp_name=$6
  local checkpoint_dir=$7
  local task_config job_name job_id

  case "${setting}" in
    easy) task_config=demo_clean_camaware_infer ;;
    hard) task_config=demo_randomized_infer ;;
    *) echo "Unknown setting: ${setting}" >&2; return 1 ;;
  esac

  job_name="rt5f_e_${SHORT[$task]}_${method}_${setting}"
  job_id=$(submit_job \
    --job-name="${job_name}" \
    --account=torch_pr_676_general \
    --partition=l40s_public \
    --gres=gpu:l40s:1 \
    --cpus-per-task=8 \
    --mem=96G \
    --time=12:00:00 \
    --dependency="afterok:${train_job}" \
    --output="/scratch/${USER}/slurm/%x-%j.out" \
    --error="/scratch/${USER}/slurm/%x-%j.err" \
    --export="ALL,TASK=${task},TASK_CONFIG=${task_config},ASSET_TASK_CONFIG=demo_clean_camaware,CONFIG_NAME=${config_name},EXP_NAME=${exp_name},CHECKPOINT_STEP=30000,CHECKPOINT_DIR=${checkpoint_dir},SEED=0,INSTRUCTION_TYPE=unseen,PI0_STEP=50,CKPT_SETTING=${TAG}_${method}_${setting}_seed0" \
    "${EVAL_SCRIPT}")
  echo "EVAL task=${task} method=${method} setting=${setting} seed=0 job=${job_id}"
}

for task in "${TASKS[@]}"; do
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

echo "Submitted the four unfinished RoboTwin tasks on the 2-GPU reroute."
