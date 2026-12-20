#!/bin/bash
#SBATCH --job-name=g3_tau_pixels
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --error=/scratch/yp2841/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --account=torch_pr_1058_general
#SBATCH --partition=cpu_short
#SBATCH --export=NONE

set -euo pipefail

REPO_ROOT=/scratch/yp2841/geometry-vla/openpi_cam
GEO_ROOT=/scratch/yp2841/geometry-vla
TASK_TMP_ROOT="${SLURM_TMPDIR:-/scratch/${USER}/tmp}/g3_tau_pixels_${SLURM_JOB_ID}"

export TMPDIR="${TASK_TMP_ROOT}/tmp"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
mkdir -p "${TMPDIR}" "${REPO_ROOT}/logs/tau_retained_pixels"

cd "${REPO_ROOT}"
source "${REPO_ROOT}/.venv/bin/activate"
python scripts/debug/audit_pi3x_retained_pixels.py \
  --dataset "LIBERO=${GEO_ROOT}/.cache/openpi/pi3x_targets_224/libero_cam_v2" \
  --dataset "RoboTwin=${GEO_ROOT}/.cache/openpi/pi3x_targets_224/robotwin_handover_block_demo_clean_camaware_50" \
  --threshold 0.05 \
  --threshold 0.1 \
  --threshold 0.2 \
  --threshold 0.3 \
  --threshold 0.4 \
  --threshold 0.5 \
  --output "${REPO_ROOT}/logs/tau_retained_pixels/retained_pixels_20260808.json"
