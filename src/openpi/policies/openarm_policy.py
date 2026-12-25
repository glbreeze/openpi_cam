"""OpenArm bimanual observations and actions in native joint order and degrees."""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.shared.openarm_cache import FrameCache


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    floating = np.issubdtype(image.dtype, np.floating)
    if image.ndim != 3 or (image.shape[0] != 3 and image.shape[-1] != 3):
        raise ValueError(f"Expected a CHW or HWC RGB image, got {image.shape}")
    if image.shape[0] == 3 and (floating or image.shape[-1] != 3):
        image = np.moveaxis(image, 0, -1)
    if floating:
        image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    return image


@dataclasses.dataclass(frozen=True)
class OpenArmInputs(transforms.DataTransformFn):
    """Map the selected external camera and both wrists to the three model views."""

    model_type: _model.ModelType = _model.ModelType.PI05

    def __call__(self, data: dict) -> dict:
        images = {
            "base_0_rgb": _parse_image(data["observation/base_image"]),
            "left_wrist_0_rgb": _parse_image(data["observation/left_wrist_image"]),
            "right_wrist_0_rgb": _parse_image(data["observation/right_wrist_image"]),
        }
        return _inputs(data, images, ("agent", "wrist", "right_wrist"))


def _inputs(data: dict, images: dict, cameras: tuple[str, ...]) -> dict:
    inputs = {
        "state": np.asarray(data["observation/state"], dtype=np.float32),
        "image": images,
        "image_mask": dict.fromkeys(images, np.True_),
    }
    if inputs["state"].shape != (16,):
        raise ValueError(f"Expected 16 OpenArm state values, got {inputs['state'].shape}")
    if "actions" in data:
        inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if inputs["actions"].shape[-1] != 16:
            raise ValueError("Expected 16 OpenArm action values")
    if "prompt" in data:
        prompt = data["prompt"]
        inputs["prompt"] = prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
    for camera in cameras:
        for parameter in ("intrinsic", "extrinsic"):
            key = f"{camera}_{parameter}"
            for source in (key, f"observation/{key}", f"observation.{key}"):
                if data.get(source) is not None:
                    inputs[key] = np.asarray(data[source], dtype=np.float32)
                    break
    for key in ("pi3x_target_xy", "pi3x_target_logz", "pi3x_target_conf"):
        if key in data:
            inputs[key] = data[key]
    return inputs


@dataclasses.dataclass(frozen=True)
class OpenArmOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :16], dtype=np.float32)}


@dataclasses.dataclass(frozen=True)
class OpenArmV1Inputs(transforms.DataTransformFn):
    """AgentView and physical right wrist occupy the first two model slots. K must match input RGB."""

    model_type: _model.ModelType = _model.ModelType.PI05
    require_geometry: bool = False

    def __call__(self, data: dict) -> dict:
        base = _parse_image(data["observation/base_image"])
        images = {
            "base_0_rgb": base,
            "left_wrist_0_rgb": _parse_image(data["observation/wrist_image"]),
            "right_wrist_0_rgb": np.zeros_like(base),
        }
        inputs = _inputs(data, images, ("agent", "wrist"))
        if self.require_geometry:
            for key in ("agent_intrinsic", "agent_extrinsic", "wrist_intrinsic", "wrist_extrinsic"):
                if key not in inputs:
                    raise ValueError(f"OpenArm v1 geometry requires {key}")
        inputs["image_mask"]["right_wrist_0_rgb"] = np.False_
        return inputs


@dataclasses.dataclass(frozen=True)
class OpenArmV1Outputs(OpenArmOutputs):
    """Both OpenArm layouts share the same native 16-D actions."""


@dataclasses.dataclass(frozen=True)
class OpenArmV1Repack(transforms.DataTransformFn):
    """Keep optional calibration and the unfiltered global row for teacher lookup."""

    wrist_camera_key: str

    def __call__(self, data: dict) -> dict:
        return {
            **data,
            "observation/base_image": data["observation.images.agent_selected"],
            "observation/wrist_image": data[self.wrist_camera_key],
            "observation/state": data["observation.state"],
            "actions": data["action"],
        }


@dataclasses.dataclass(frozen=True)
class OpenArmPi3xMmapTargetLoader(transforms.DataTransformFn):
    root: str | None
    wrist_role: str = "wrist_right"

    def __post_init__(self):
        if self.root:
            object.__setattr__(self, "_cache", FrameCache(self.root))

    def __call__(self, data: dict) -> dict:
        if not self.root:
            raise ValueError("Set OPENARM_PI3X_CACHE_DIR to the pi3x_224 directory for distillation")
        index = int(data["index"])
        roles = (data["agent_cam_name"], self.wrist_role)
        for field, target, channels in (("xy", "xy", 2), ("log_z", "logz", 1), ("conf", "conf", 1)):
            frames = [
                self._cache.open(f"{role}/{field}", channels, np.float16, length=data.get("total_frames"))[index]
                for role in roles
            ]
            data[f"pi3x_target_{target}"] = np.stack(frames, dtype=np.float32)
        return data
