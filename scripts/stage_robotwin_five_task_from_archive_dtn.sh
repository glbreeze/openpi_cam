#!/bin/bash
# Run on a Torch data-transfer node (dtn*.hpc.nyu.edu), never a login or
# compute node. Stages only the artifacts needed by the five-task experiment.

set -euo pipefail

node=$(hostname -s)
if [[ "${node}" != dtn* ]]; then
  echo "Refusing to run on ${node}; use a Torch DTN." >&2
  exit 1
fi

GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
ARCHIVE_ROOT=${ARCHIVE_ROOT:-/archive/yp2841/geometry-vla}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-50}

validate_cache() {
  local root=$1
  local cam count
  for cam in agent wrist right_wrist; do
    [[ -d "${root}/${cam}" ]] || {
      echo "Missing ${root}/${cam}" >&2
      return 1
    }
    count=$(find "${root}/${cam}" -maxdepth 1 -type f -name 'episode_*.npz' | wc -l)
    [[ "${count}" -eq "${EXPECTED_EPISODES}" ]] || {
      echo "Expected ${EXPECTED_EPISODES} ${cam} episodes in ${root}; found ${count}." >&2
      return 1
    }
  done
}

for task in beat_block_hammer handover_block lift_pot place_container_plate stack_bowls_two; do
  slug="robotwin_${task}_demo_clean_camaware_50"
  source_root="${ARCHIVE_ROOT}/.cache/openpi/gt_point_targets_224/${slug}"
  dest_root="${GEO_ROOT}/.cache/openpi/gt_point_targets_224/${slug}"

  if validate_cache "${dest_root}" 2>/dev/null; then
    echo "[skip] cache already ready: ${task}"
    continue
  fi

  [[ -d "${source_root}" ]] || {
    echo "Missing archive cache: ${source_root}" >&2
    exit 1
  }
  mkdir -p "${dest_root}"
  echo "[stage] GT cache: ${task}"
  rsync -a --partial --info=stats2 "${source_root}/" "${dest_root}/"

  for mapping in cam_high:agent cam_left_wrist:wrist cam_right_wrist:right_wrist; do
    alias_name=${mapping%%:*}
    model_name=${mapping##*:}
    if [[ -d "${dest_root}/${alias_name}" && ! -e "${dest_root}/${model_name}" ]]; then
      mv "${dest_root}/${alias_name}" "${dest_root}/${model_name}"
    fi
  done
  validate_cache "${dest_root}"
  du -sh "${dest_root}"
done

stage_eval_checkpoint() {
  local source_dir=$1
  local dest_dir=$2
  local asset_id=$3

  if [[ -f "${dest_dir}/model.safetensors" && -f "${dest_dir}/assets/${asset_id}/norm_stats.json" ]]; then
    echo "[skip] eval checkpoint already ready: ${dest_dir}"
    return 0
  fi

  [[ -d "${source_dir}" ]] || {
    echo "Missing archive checkpoint: ${source_dir}" >&2
    return 1
  }
  mkdir -p "${dest_dir}"
  echo "[stage] eval checkpoint: ${dest_dir}"
  rsync -a --partial --info=stats2 \
    --include='/model.safetensors' \
    --include='/assets/' \
    --include='/assets/***' \
    --exclude='*' \
    "${source_dir}/" "${dest_dir}/"

  [[ -f "${dest_dir}/model.safetensors" ]] || {
    echo "Missing staged model: ${dest_dir}/model.safetensors" >&2
    return 1
  }
  [[ -f "${dest_dir}/assets/${asset_id}/norm_stats.json" ]] || {
    echo "Missing staged norm stats under ${dest_dir}/assets/${asset_id}" >&2
    return 1
  }
  du -sh "${dest_dir}"
}

asset_id=robotwin/handover_block_demo_clean_camaware_50
stage_eval_checkpoint \
  "${ARCHIVE_ROOT}/openpi_cam/checkpoints/pi0_robotwin_cam_baseline/baseline_handover_block_natfix_prio_20260511/30000" \
  "${GEO_ROOT}/openpi_cam/checkpoints/pi0_robotwin_cam_baseline/baseline_handover_block_natfix_prio_20260511/30000" \
  "${asset_id}"
stage_eval_checkpoint \
  "${ARCHIVE_ROOT}/openpi_cam/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly/stage2_handover_block_gtonly_fgfg_ha2_20260516/30000" \
  "${GEO_ROOT}/openpi_cam/checkpoints/pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly/stage2_handover_block_gtonly_fgfg_ha2_20260516/30000" \
  "${asset_id}"

echo "Five-task RoboTwin archive staging complete on ${node}."
