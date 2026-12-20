"""OpenArm bimanual observations and actions in native joint order and degrees."""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model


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
        for camera in ("agent", "wrist", "right_wrist"):
            for parameter in ("intrinsic", "extrinsic"):
                key = f"{camera}_{parameter}"
                for source in (key, f"observation/{key}", f"observation.{key}"):
                    if source in data:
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
