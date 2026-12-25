# OpenArm v1.0

## Current

The PyTorch recipes use one randomly selected external camera and the physical right wrist. They share 16-D state and action normalization. Both seven-joint blocks use deltas from the current state, and the two grippers stay absolute. The original three-camera recipes remain available.

| Recipe | Steps | Trainable parameters | Action / point loss weights |
| --- | ---: | --- | --- |
| `pi05_openarm_v1_baseline` | 30,000 | Full π₀.₅ | 1 / 0 |
| `pi05_openarm_v1_spatial_forcing` | 30,000 | Full π₀.₅ and point head | 1 / 0.05 |
| `pi05_openarm_v1_plucker_ray` | 30,000 | Full π₀.₅ and six-channel ray embedding | 1 / 0 |
| `pi05_openarm_v1_g3vla_stage1` | 5,000 | Cross-view fusion including PRoPE, ray embedding, point head | 0.1 / 1 |
| `pi05_openarm_v1_g3vla_stage2` | 30,000 | Full model | 1 / 0.05 |
| `pi05_openarm_v1_noprope_stage1` | 5,000 | Cross-view fusion, ray embedding, point head | 0.1 / 1 |
| `pi05_openarm_v1_noprope_stage2` | 30,000 | Full model | 1 / 0.05 |

## Camera and calibration contract

Send `observation/base_image`, `observation/wrist_image`, `observation/state`, and `prompt` at inference. For geometry models also send `agent_intrinsic`, `agent_extrinsic`, `wrist_intrinsic`, and `wrist_extrinsic`. The physical right wrist occupies `left_wrist_0_rgb`. The third slot is black and masked, with no calibration or teacher target. Both teacher views follow the order [external, wrist].

Spatial Forcing trains on cached Pi3X targets and needs only RGB, state and prompt at inference. The teacher cache builder uses intrinsics. Once cached, the auxiliary loss uses only the targets and view masks. Plücker Ray needs both cameras' intrinsics and poses at training and inference. It uses the direction and moment in the robot base frame and needs no teacher cache. Both recipes start from `OPENPI_PI05_BASE_DIR` and disable geometric augmentation.

For training, use one LeRobot v3.0 root. Put the sidecar at `meta/calibration.npz` or set `OPENARM_CALIBRATION_PATH`. Baseline and Spatial Forcing can run without calibration. Geometry training requires it. Use OpenCV camera-to-base transforms in metres. For N original rows and E episodes ordered by dataset start, supply the following arrays.

- `T_<agent role>` has shape [E,4,4]. Repeat the pose for episodes from the same calibrated take. `T_wrist_right` has shape [N,4,4].
- `K_<role>` describes original video pixels and has shape [3,3] or [E,3,3]. The wrist normally uses a single matrix. Optional `K_224_<role>` describes the letterboxed image.
- Each intrinsic must describe the accompanying RGB. Raw MP4 decoding uses raw K. The first resize updates K. Cached RGB and Pi3X use K_224 directly when present, otherwise derive it from raw K and the source shape in `meta/info.json`. A resize at the current dimensions leaves K unchanged. For 640×480 → 224×224, the resized image is 224×168 and the first 28 rows are padding. Multiply fx, fy and cx by 0.35 and set cy′ = 0.35 cy + 28. Clients sending 224² RGB must send the corresponding K_224.
- The distillation recipes disable random crops and rotations to preserve pixel alignment. Color jitter stays enabled. The 224² teacher uses raw log depth and confidence logits. The top and bottom 28 rows get logit −20 for the OpenArm 4:3 streams.

## Prepare and train

Use the repository's PyTorch environment with its [Transformers replacements](../README.md). Set the following paths before launching each process. The base and stage-one weight paths point to directories containing `model.safetensors`.

```bash
export OPENARM_DATASET_DIR=/path/to/v3
export OPENPI_PI05_BASE_DIR=/path/to/pi05_base
export OPENARM_ASSETS_DIR=/path/to/shared/assets
export OPENARM_ASSET_ID=openarm
export OPENARM_ACTIVE_INDICES_PATH=/path/to/active_indices.json
CACHE=/path/to/cache

.venv/bin/python scripts/prepare_openarm_v1_cache.py \
  --dataset-root "$OPENARM_DATASET_DIR" --out-dir "$CACHE" \
  --roles agent agent_3 agent_5 wrist_right --rgb
export OPENARM_RGB_CACHE_DIR="$CACHE/rgb_224"

.venv/bin/python scripts/compute_norm_stats.py --config-name pi05_openarm_v1_baseline
.venv/bin/python scripts/train_pytorch.py pi05_openarm_v1_baseline --exp-name baseline

.venv/bin/python scripts/prepare_openarm_v1_cache.py \
  --dataset-root "$OPENARM_DATASET_DIR" --out-dir "$CACHE" \
  --roles agent agent_3 agent_5 wrist_right --pi3x --pi3x-ckpt yyfz233/Pi3X --batch-size 32
export OPENARM_PI3X_CACHE_DIR="$CACHE/pi3x_224"
.venv/bin/python scripts/train_pytorch.py pi05_openarm_v1_g3vla_stage1 --exp-name geometry
export OPENARM_STAGE1_WEIGHT_PATH="$PWD/checkpoints/pi05_openarm_v1_g3vla_stage1/geometry/5000"
.venv/bin/python scripts/train_pytorch.py pi05_openarm_v1_g3vla_stage2 --exp-name geometry
```

The cache builder accepts both flags in one run. It imports `pi3.models.pi3x.Pi3X` from `--pi3x-repo`, `PI3X_REPO`, the Torch default `/scratch/yp2841/geometry-vla/Pi3X_Libero`, or the installed package. A local checkpoint file or Hugging Face model directory can replace the Hub ID. Keep caches specific to the dataset and calibration. Rebuild them when either changes. Check each output directory's `manifest.json` for the unfiltered row count per role before training.

RGB files are uint8 `rgb_224/<role>.npy`. Teacher files are FP16 `pi3x_224/<role>/{xy,log_z,conf}.npy`. Both are indexed by original global row. The combined payload is 551,936 bytes per frame per camera. A missing RGB file falls back to PyAV. Missing teacher files are errors for distillation.

Omit `OPENARM_ACTIVE_INDICES_PATH` to compute the 15-step idle filter locally. All recipes default to `assets/pi05_openarm_v1_baseline/openarm/norm_stats.json`. Set `OPENARM_TRAIN_AGENT_CAMERAS=agent_5` for a single camera or provide a comma-separated list of roles or full video keys. Prepare caches and calibration for every selected role. Match each stage two to its own stage-one checkpoint. Without `OPENARM_STAGE1_WEIGHT_PATH`, stage two starts from the base model.
