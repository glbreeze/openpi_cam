#!/bin/bash
#SBATCH --job-name=rtw_stage_gt
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --error=/scratch/yp2841/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cs
#SBATCH --export=ALL

set -euo pipefail

GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
ARCHIVE_ROOT=${ARCHIVE_ROOT:-/archive/${USER}/geometry-vla}
TASK_NAME=${TASK_NAME:?Set TASK_NAME to a RoboTwin task}
REPO_ID=${REPO_ID:-robotwin/${TASK_NAME}_demo_clean_camaware_50}
SLUG=${REPO_ID//\//_}
SOURCE_ROOT=${SOURCE_ROOT:-${ARCHIVE_ROOT}/.cache/openpi/gt_point_targets_224/${SLUG}}
DEST_ROOT=${DEST_ROOT:-${GEO_ROOT}/.cache/openpi/gt_point_targets_224/${SLUG}}
STAGING_ROOT=${DEST_ROOT}.staging

validate_cache() {
  local root=$1
  local cam count
  for cam in agent wrist right_wrist; do
    if [[ ! -d "${root}/${cam}" ]]; then
      echo "Missing ${root}/${cam}" >&2
      return 1
    fi
    count=$(find "${root}/${cam}" -maxdepth 1 -type f -name 'episode_*.npz' | wc -l)
    if [[ "${count}" -ne 50 ]]; then
      echo "Expected 50 ${cam} episodes under ${root}; found ${count}." >&2
      return 1
    fi
  done
}

if [[ ! -d "${SOURCE_ROOT}" ]]; then
  echo "Missing archived GT cache: ${SOURCE_ROOT}" >&2
  exit 1
fi

if [[ -e "${DEST_ROOT}" ]]; then
  validate_cache "${DEST_ROOT}"
  echo "GT cache already staged: ${DEST_ROOT}"
  du -sh "${DEST_ROOT}"
  exit 0
fi

mkdir -p "$(dirname "${DEST_ROOT}")" "${STAGING_ROOT}"
echo "Staging ${SOURCE_ROOT} -> ${STAGING_ROOT}"
rsync -a --partial "${SOURCE_ROOT}/" "${STAGING_ROOT}/"

# Four archived caches already use model-side names. The newer standalone
# stack_bowls_two cache used LeRobot camera names; normalize those without
# recomputing point maps.
for mapping in cam_high:agent cam_left_wrist:wrist cam_right_wrist:right_wrist; do
  alias_name=${mapping%%:*}
  model_name=${mapping##*:}
  if [[ -d "${STAGING_ROOT}/${alias_name}" && ! -e "${STAGING_ROOT}/${model_name}" ]]; then
    mv "${STAGING_ROOT}/${alias_name}" "${STAGING_ROOT}/${model_name}"
  fi
done

validate_cache "${STAGING_ROOT}"
mv "${STAGING_ROOT}" "${DEST_ROOT}"
du -sh "${DEST_ROOT}"
echo "GT cache ready: ${DEST_ROOT}"
