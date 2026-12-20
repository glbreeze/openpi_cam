#!/bin/bash
#SBATCH --job-name=g3_calib_summary
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --account=torch_pr_1058_general
#SBATCH --partition=cpu_short
#SBATCH --export=NONE

set -euo pipefail

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
MODEL_ROOT="${REPO_ROOT}/logs/eval_libero_calibration/g3vla_pi0_main_30k"
PROBE_ROOT="${REPO_ROOT}/logs/eval_libero_calibration_sensitivity/g3vla_pi0_main_30k"
OUTPUT_PREFIX="${REPO_ROOT}/logs/eval_libero_calibration_evidence/summary_${SLURM_JOB_ID}"

export TMPDIR="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_calib_summary_${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR}/xdg_cache"
mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "$(dirname "${OUTPUT_PREFIX}")"

cd "${REPO_ROOT}"
source "${REPO_ROOT}/.venv/bin/activate"
python scripts/summarize_libero_calibration_evidence.py \
  --rollout-root "${MODEL_ROOT}" \
  --probe-root "${PROBE_ROOT}" \
  --output-prefix "${OUTPUT_PREFIX}"
