#!/bin/bash
#SBATCH --job-name=merge_robotwin_subset
#SBATCH --output=/scratch/yp2841/geometry-vla/openpi_cam/log/merge_robotwin_subset/slurm-%j.out
#SBATCH --error=/scratch/yp2841/geometry-vla/openpi_cam/log/merge_robotwin_subset/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cs
#SBATCH --export=ALL

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/scratch/yp2841/geometry-vla/openpi_cam}
GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
OPENPI_CACHE_DIR=${OPENPI_CACHE_DIR:-${GEO_ROOT}/.cache/openpi}

OUT_REPO_ID=${OUT_REPO_ID:-robotwin/open_laptop_stack_bowls_two_demo_clean_camaware_100}
OUT_SLUG=${OUT_REPO_ID//\//_}
INPUT_COUNT=${INPUT_COUNT:-2}

INPUT_REPO_1=${INPUT_REPO_1:-${GEO_ROOT}/robotwin/open_laptop_demo_clean_camaware_50}
INPUT_REPO_2=${INPUT_REPO_2:-${GEO_ROOT}/robotwin/stack_bowls_two_demo_clean_camaware_50}
INPUT_GT_1=${INPUT_GT_1:-${OPENPI_CACHE_DIR}/gt_point_targets_224/robotwin_open_laptop_demo_clean_camaware_50}
INPUT_GT_2=${INPUT_GT_2:-${OPENPI_CACHE_DIR}/gt_point_targets_224/robotwin_stack_bowls_two_demo_clean_camaware_50}
OUTPUT_REPO=${OUTPUT_REPO:-${GEO_ROOT}/${OUT_REPO_ID}}
OUTPUT_GT=${OUTPUT_GT:-${OPENPI_CACHE_DIR}/gt_point_targets_224/${OUT_SLUG}}

JOB_TMP_BASE="${SLURM_TMPDIR:-/tmp/$USER}"
JOB_TMP_ROOT="${JOB_TMP_BASE}/merge_robotwin_subset_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_TMP_ROOT}/tmp"
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"
export HOME="${JOB_TMP_ROOT}/home"
export XDG_CACHE_HOME="${JOB_TMP_ROOT}/xdg_cache"
export XDG_CONFIG_HOME="${JOB_TMP_ROOT}/xdg_config"
export XDG_STATE_HOME="${JOB_TMP_ROOT}/xdg_state"

mkdir -p "${TMPDIR}" "${HOME}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_STATE_HOME}" \
  /scratch/yp2841/geometry-vla/openpi_cam/log/merge_robotwin_subset
chmod 700 "${TMPDIR}" "${HOME}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_STATE_HOME}" || true

cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/env/activate_env.sh"

echo "===== MERGE ROBOTWIN SUBSET ====="
echo "output repo : ${OUTPUT_REPO}"
echo "output gt   : ${OUTPUT_GT}"
hostname
python -V
date

merge_args=()
for idx in $(seq 1 "${INPUT_COUNT}"); do
  repo_var="INPUT_REPO_${idx}"
  gt_var="INPUT_GT_${idx}"
  input_repo=${!repo_var:-}
  input_gt=${!gt_var:-}
  [[ -n "${input_repo}" && -n "${input_gt}" ]] || {
    echo "Missing paired ${repo_var}/${gt_var} for INPUT_COUNT=${INPUT_COUNT}." >&2
    exit 1
  }
  echo "input repo ${idx}: ${input_repo}"
  echo "input gt ${idx}  : ${input_gt}"
  merge_args+=(--input-repo "${input_repo}" --input-gt "${input_gt}")
done

python scripts/merge_robotwin_lerobot_subset.py \
  "${merge_args[@]}" \
  --output-repo "${OUTPUT_REPO}" \
  --output-gt "${OUTPUT_GT}"

test -f "${OUTPUT_REPO}/meta/info.json"
expected_episodes=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "${OUTPUT_REPO}/meta/info.json")
test "$(find "${OUTPUT_REPO}/data" -name 'episode_*.parquet' | wc -l)" = "${expected_episodes}"
test "$(find "${OUTPUT_GT}" -name 'episode_*.npz' | wc -l)" = "$((3 * expected_episodes))"

du -sh "${OUTPUT_REPO}" "${OUTPUT_GT}"
echo "Merged subset ready."
