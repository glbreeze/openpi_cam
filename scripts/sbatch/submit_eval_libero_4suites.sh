#!/usr/bin/env bash
# Fan out a 4-suite LIBERO eval for one checkpoint in this repo.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
SBATCH_SCRIPT="${REPO_ROOT}/scripts/sbatch/infer_libero_4suite.sbatch"

export CONFIG_NAME=${CONFIG_NAME:-pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_gtscale}
export EXP_NAME=${EXP_NAME:-pi0_libero_cam_v2_prope_ray_view_distill_fullres_4suite_stage2_gtscale_769adv_4gpu_b32_30k_from_2gpu_s1}
export STEP=${STEP:-30000}
export MODEL_NAME=${MODEL_NAME:-stage2_gtscale}
export CHECKPOINT_ASSET_ID=${CHECKPOINT_ASSET_ID:-glbreeze/libero_cam_v2}
export SERVE_ASSET_ID=${SERVE_ASSET_ID:-glbreeze/libero_object_cam_v3}

mkdir -p "${REPO_ROOT}/logs/eval_libero"

ckpt_dir="${REPO_ROOT}/checkpoints/${CONFIG_NAME}/${EXP_NAME}/${STEP}"
if [[ ! -f "${ckpt_dir}/model.safetensors" ]]; then
  echo "Checkpoint not found: ${ckpt_dir}/model.safetensors" >&2
  exit 1
fi

SUITES=(libero_spatial libero_object libero_goal libero_10)
for SUITE in "${SUITES[@]}"; do
  export SUITE_NAME="${SUITE}"
  sbatch \
    --job-name="eval_${MODEL_NAME}_${SUITE}" \
    "${SBATCH_SCRIPT}"
done
