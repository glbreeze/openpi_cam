"""Deterministic camera-calibration perturbations for LIBERO evaluation.

LIBERO exposes camera-to-world transforms. Extrinsic biases below are therefore
right-composed with the reported transform, i.e. in the camera-local frame.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

VALID_PERTURBATIONS = (
    "none",
    "intrinsics_focal_0.5",
    "intrinsics_focal_0.75",
    "intrinsics_focal_0.9",
    "intrinsics_focal_1.1",
    "intrinsics_focal_1.25",
    "intrinsics_focal_1.5",
    "intrinsics_principal_10px",
    "intrinsics_principal_20px",
    "intrinsics_principal_40px",
    "intrinsics_both_identity",
    "intrinsics_both_random_episode",
    "intrinsics_both_random_query",
    "extrinsics_wrist_1cm_1deg",
    "extrinsics_wrist_2cm_2deg",
    "extrinsics_wrist_trans_5cm",
    "extrinsics_wrist_trans_10cm",
    "extrinsics_wrist_trans_20cm",
    "extrinsics_wrist_rot_5deg",
    "extrinsics_wrist_rot_15deg",
    "extrinsics_wrist_rot_30deg",
    "extrinsics_wrist_frozen",
    "extrinsics_swapped",
    "extrinsics_both_identity",
    "extrinsics_both_random_episode",
    "extrinsics_both_random_query",
    "calibration_all_identity",
    "calibration_all_random_episode",
    "calibration_all_random_query",
)


@dataclasses.dataclass
class PerturbationState:
    """Per-episode state used by temporal perturbations."""

    random_seed: int = 0
    frozen_wrist_extrinsic: np.ndarray | None = None
    random_agent_extrinsic: np.ndarray | None = None
    random_wrist_extrinsic: np.ndarray | None = None
    random_agent_intrinsic: np.ndarray | None = None
    random_wrist_intrinsic: np.ndarray | None = None
    rng: np.random.Generator = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.random_seed)


def perturbation_spec(mode: str) -> dict[str, object]:
    """Return a JSON-serializable description of a perturbation preset."""

    _validate_mode(mode)
    specs: dict[str, dict[str, object]] = {
        "none": {},
        "intrinsics_focal_0.5": {"cameras": "both", "focal_scale": 0.5},
        "intrinsics_focal_0.75": {"cameras": "both", "focal_scale": 0.75},
        "intrinsics_focal_0.9": {"cameras": "both", "focal_scale": 0.9},
        "intrinsics_focal_1.1": {"cameras": "both", "focal_scale": 1.1},
        "intrinsics_focal_1.25": {"cameras": "both", "focal_scale": 1.25},
        "intrinsics_focal_1.5": {"cameras": "both", "focal_scale": 1.5},
        "intrinsics_principal_10px": {
            "cameras": "both",
            "principal_point_shift_px": [10.0, 10.0],
        },
        "intrinsics_principal_20px": {
            "cameras": "both",
            "principal_point_shift_px": [20.0, 20.0],
        },
        "intrinsics_principal_40px": {
            "cameras": "both",
            "principal_point_shift_px": [40.0, 40.0],
        },
        "intrinsics_both_identity": {
            "cameras": "both",
            "behavior": "replace both intrinsics with identity",
        },
        "intrinsics_both_random_episode": {
            "cameras": "both",
            "behavior": "independent valid random pinhole K, held fixed for the episode",
            "focal_scale_distribution": "independent log-uniform[0.02, 4.0]",
            "principal_point_distribution": "independent uniform[-1, 2] image extents",
        },
        "intrinsics_both_random_query": {
            "cameras": "both",
            "behavior": "independent valid random pinhole K, resampled at every policy query",
            "focal_scale_distribution": "independent log-uniform[0.02, 4.0]",
            "principal_point_distribution": "independent uniform[-1, 2] image extents",
        },
        "extrinsics_wrist_1cm_1deg": {
            "camera": "wrist",
            "local_translation_m": [0.01, 0.0, 0.0],
            "local_rotation_axis": "z",
            "rotation_deg": 1.0,
        },
        "extrinsics_wrist_2cm_2deg": {
            "camera": "wrist",
            "local_translation_m": [0.02, 0.0, 0.0],
            "local_rotation_axis": "z",
            "rotation_deg": 2.0,
        },
        "extrinsics_wrist_trans_5cm": {
            "camera": "wrist",
            "local_translation_m": [0.05, 0.0, 0.0],
            "rotation_deg": 0.0,
        },
        "extrinsics_wrist_trans_10cm": {
            "camera": "wrist",
            "local_translation_m": [0.10, 0.0, 0.0],
            "rotation_deg": 0.0,
        },
        "extrinsics_wrist_trans_20cm": {
            "camera": "wrist",
            "local_translation_m": [0.20, 0.0, 0.0],
            "rotation_deg": 0.0,
        },
        "extrinsics_wrist_rot_5deg": {
            "camera": "wrist",
            "local_translation_m": [0.0, 0.0, 0.0],
            "local_rotation_axis": "z",
            "rotation_deg": 5.0,
        },
        "extrinsics_wrist_rot_15deg": {
            "camera": "wrist",
            "local_translation_m": [0.0, 0.0, 0.0],
            "local_rotation_axis": "z",
            "rotation_deg": 15.0,
        },
        "extrinsics_wrist_rot_30deg": {
            "camera": "wrist",
            "local_translation_m": [0.0, 0.0, 0.0],
            "local_rotation_axis": "z",
            "rotation_deg": 30.0,
        },
        "extrinsics_wrist_frozen": {
            "camera": "wrist",
            "behavior": "hold first policy-query camera-to-world transform for the episode",
        },
        "extrinsics_swapped": {"behavior": "swap agent and wrist camera-to-world transforms"},
        "extrinsics_both_identity": {
            "cameras": "both",
            "behavior": "replace both camera-to-world transforms with identity",
        },
        "extrinsics_both_random_episode": {
            "cameras": "both",
            "behavior": "independent valid random SE(3), held fixed for the episode",
            "rotation_distribution": "uniform SO(3)",
            "translation_distribution_m": "independent uniform[-1, 1] per axis",
        },
        "extrinsics_both_random_query": {
            "cameras": "both",
            "behavior": "independent valid random SE(3), resampled at every policy query",
            "rotation_distribution": "uniform SO(3)",
            "translation_distribution_m": "independent uniform[-1, 1] per axis",
        },
        "calibration_all_identity": {
            "cameras": "both",
            "behavior": "replace both K and camera-to-world transforms with identity",
        },
        "calibration_all_random_episode": {
            "cameras": "both",
            "behavior": "independent random valid K and SE(3), held fixed for the episode",
            "focal_scale_distribution": "independent log-uniform[0.02, 4.0]",
            "principal_point_distribution": "independent uniform[-1, 2] image extents",
            "rotation_distribution": "uniform SO(3)",
            "translation_distribution_m": "independent uniform[-1, 1] per axis",
        },
        "calibration_all_random_query": {
            "cameras": "both",
            "behavior": "independent random valid K and SE(3), resampled at every policy query",
            "focal_scale_distribution": "independent log-uniform[0.02, 4.0]",
            "principal_point_distribution": "independent uniform[-1, 2] image extents",
            "rotation_distribution": "uniform SO(3)",
            "translation_distribution_m": "independent uniform[-1, 1] per axis",
        },
    }
    return {"mode": mode, **specs[mode]}


def apply_calibration_perturbation(
    mode: str,
    agent_intrinsic: np.ndarray,
    wrist_intrinsic: np.ndarray,
    agent_extrinsic: np.ndarray,
    wrist_extrinsic: np.ndarray,
    *,
    state: PerturbationState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply one preset without mutating simulator-owned calibration arrays."""

    _validate_mode(mode)
    agent_k = np.asarray(agent_intrinsic, dtype=np.float32).copy()
    wrist_k = np.asarray(wrist_intrinsic, dtype=np.float32).copy()
    agent_t = np.asarray(agent_extrinsic, dtype=np.float32).copy()
    wrist_t = np.asarray(wrist_extrinsic, dtype=np.float32).copy()

    if mode.startswith("intrinsics_focal_"):
        scale = float(mode.rsplit("_", maxsplit=1)[1])
        for intrinsic in (agent_k, wrist_k):
            intrinsic[0, 0] *= scale
            intrinsic[1, 1] *= scale
    elif mode.startswith("intrinsics_principal_"):
        shift_px = float(mode.removeprefix("intrinsics_principal_").removesuffix("px"))
        for intrinsic in (agent_k, wrist_k):
            intrinsic[0, 2] += shift_px
            intrinsic[1, 2] += shift_px
    elif mode == "intrinsics_both_identity":
        agent_k = np.eye(3, dtype=np.float32)
        wrist_k = np.eye(3, dtype=np.float32)
    elif mode in ("intrinsics_both_random_episode", "calibration_all_random_episode"):
        if state.random_agent_intrinsic is None:
            state.random_agent_intrinsic = _random_intrinsic(state.rng, agent_k)
            state.random_wrist_intrinsic = _random_intrinsic(state.rng, wrist_k)
        agent_k = state.random_agent_intrinsic.copy()
        wrist_k = state.random_wrist_intrinsic.copy()
    elif mode in ("intrinsics_both_random_query", "calibration_all_random_query"):
        agent_k = _random_intrinsic(state.rng, agent_k)
        wrist_k = _random_intrinsic(state.rng, wrist_k)
    elif mode in ("extrinsics_wrist_1cm_1deg", "extrinsics_wrist_2cm_2deg"):
        translation_m, rotation_deg = (
            (0.01, 1.0) if mode == "extrinsics_wrist_1cm_1deg" else (0.02, 2.0)
        )
        wrist_t = wrist_t @ _local_se3_bias(translation_m, rotation_deg)
    elif mode.startswith("extrinsics_wrist_trans_"):
        translation_cm = float(mode.removeprefix("extrinsics_wrist_trans_").removesuffix("cm"))
        wrist_t = wrist_t @ _local_se3_bias(translation_cm / 100.0, 0.0)
    elif mode.startswith("extrinsics_wrist_rot_"):
        rotation_deg = float(mode.removeprefix("extrinsics_wrist_rot_").removesuffix("deg"))
        wrist_t = wrist_t @ _local_se3_bias(0.0, rotation_deg)
    elif mode == "extrinsics_wrist_frozen":
        if state.frozen_wrist_extrinsic is None:
            state.frozen_wrist_extrinsic = wrist_t.copy()
        wrist_t = state.frozen_wrist_extrinsic.copy()
    elif mode == "extrinsics_swapped":
        agent_t, wrist_t = wrist_t, agent_t
    elif mode in ("extrinsics_both_identity", "calibration_all_identity"):
        agent_t = np.eye(4, dtype=np.float32)
        wrist_t = np.eye(4, dtype=np.float32)
    elif mode in ("extrinsics_both_random_episode", "calibration_all_random_episode"):
        if state.random_agent_extrinsic is None:
            state.random_agent_extrinsic = _random_se3(state.rng)
            state.random_wrist_extrinsic = _random_se3(state.rng)
        agent_t = state.random_agent_extrinsic.copy()
        wrist_t = state.random_wrist_extrinsic.copy()
    elif mode in ("extrinsics_both_random_query", "calibration_all_random_query"):
        agent_t = _random_se3(state.rng)
        wrist_t = _random_se3(state.rng)

    if mode == "calibration_all_identity":
        agent_k = np.eye(3, dtype=np.float32)
        wrist_k = np.eye(3, dtype=np.float32)
    elif mode == "calibration_all_random_episode":
        if state.random_agent_extrinsic is None:
            state.random_agent_extrinsic = _random_se3(state.rng)
            state.random_wrist_extrinsic = _random_se3(state.rng)
        agent_t = state.random_agent_extrinsic.copy()
        wrist_t = state.random_wrist_extrinsic.copy()
    elif mode == "calibration_all_random_query":
        agent_t = _random_se3(state.rng)
        wrist_t = _random_se3(state.rng)

    return agent_k, wrist_k, agent_t, wrist_t


def _local_se3_bias(translation_m: float, rotation_deg: float) -> np.ndarray:
    theta = math.radians(rotation_deg)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    delta = np.eye(4, dtype=np.float32)
    delta[:3, :3] = np.array(
        [[cos_theta, -sin_theta, 0.0], [sin_theta, cos_theta, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    delta[:3, 3] = np.array([translation_m, 0.0, 0.0], dtype=np.float32)
    return delta


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    """Sample a valid camera-to-world transform with a Haar-uniform rotation."""

    quat = rng.normal(size=4)
    quat /= np.linalg.norm(quat)
    w, x, y, z = quat
    rotation = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rotation
    transform[:3, 3] = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
    return transform


def _random_intrinsic(rng: np.random.Generator, reference: np.ndarray) -> np.ndarray:
    """Sample a severe but finite and invertible pinhole intrinsic matrix.

    Sampling remains within the mathematical pinhole family so any downstream
    performance change cannot be attributed to a singular matrix or NaNs. The
    broad log-focal and off-image principal-point ranges deliberately destroy
    the image/ray correspondence while retaining a well-defined inverse.
    """

    reference = np.asarray(reference, dtype=np.float64)
    width = max(2.0 * abs(float(reference[0, 2])), 1.0)
    height = max(2.0 * abs(float(reference[1, 2])), 1.0)
    focal_x = max(abs(float(reference[0, 0])), 1.0)
    focal_y = max(abs(float(reference[1, 1])), 1.0)
    scale_x, scale_y = np.exp(rng.uniform(np.log(0.02), np.log(4.0), size=2))

    intrinsic = np.eye(3, dtype=np.float32)
    intrinsic[0, 0] = focal_x * scale_x
    intrinsic[1, 1] = focal_y * scale_y
    intrinsic[0, 2] = rng.uniform(-width, 2.0 * width)
    intrinsic[1, 2] = rng.uniform(-height, 2.0 * height)
    return intrinsic


def _validate_mode(mode: str) -> None:
    if mode not in VALID_PERTURBATIONS:
        choices = ", ".join(VALID_PERTURBATIONS)
        raise ValueError(f"Unknown calibration perturbation {mode!r}; choose one of: {choices}")
