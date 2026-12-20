#!/bin/bash
#SBATCH --job-name=rtw_stage_ckpt
#SBATCH --output=/scratch/yp2841/slurm/%x-%j.out
#SBATCH --error=/scratch/yp2841/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cs
#SBATCH --export=ALL

set -euo pipefail

SOURCE_DIR=${SOURCE_DIR:?Set SOURCE_DIR to the archived checkpoint step}
DEST_DIR=${DEST_DIR:?Set DEST_DIR to the scratch checkpoint step}
ASSET_ID=${ASSET_ID:?Set ASSET_ID to the norm-stats asset id}
STAGING_DIR=${DEST_DIR}.staging

validate_checkpoint() {
  local root=$1
  for required in \
    "${root}/model.safetensors" \
    "${root}/assets/${ASSET_ID}/norm_stats.json"; do
    if [[ ! -f "${required}" ]]; then
      echo "Missing checkpoint artifact: ${required}" >&2
      return 1
    fi
  done
}

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "Missing archived checkpoint: ${SOURCE_DIR}" >&2
  exit 1
fi

if [[ -e "${DEST_DIR}" ]]; then
  validate_checkpoint "${DEST_DIR}"
  echo "Checkpoint already staged: ${DEST_DIR}"
  du -sh "${DEST_DIR}"
  exit 0
fi

mkdir -p "$(dirname "${DEST_DIR}")" "${STAGING_DIR}"
echo "Staging ${SOURCE_DIR} -> ${STAGING_DIR}"
rsync -a --partial "${SOURCE_DIR}/" "${STAGING_DIR}/"
validate_checkpoint "${STAGING_DIR}"
mv "${STAGING_DIR}" "${DEST_DIR}"
du -sh "${DEST_DIR}"
echo "Checkpoint ready: ${DEST_DIR}"
