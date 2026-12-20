"""OpenArm v1 global-row caches and OpenCV camera calibration."""

import os
from pathlib import Path

import numpy as np

from openpi import transforms


class FrameCache:
    """Read-only maps owned by one process. Never pickle a mapped dataset into a spawned worker."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self._pid = os.getpid()
        self._arrays = {}

    def __reduce__(self):
        return type(self), (self.root,)

    def open(self, name: str, channels: int, dtype, *, length: int | None = None) -> np.memmap:
        if self._pid != os.getpid():
            self._arrays.clear()
            self._pid = os.getpid()
        if name not in self._arrays:
            path = self.root / f"{name}.npy"
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                array.dtype != dtype
                or array.shape[1:] != (224, 224, channels)
                or (length is not None and len(array) != length)
            ):
                raise ValueError(f"Invalid OpenArm cache {path}: {array.shape}, {array.dtype}")
            self._arrays[name] = array
        return self._arrays[name]


def video_hw(feature: dict) -> tuple[int, int]:
    """LeRobot video features may be HWC or CHW."""
    shape = feature["shape"]
    if len(shape) == 3 and shape[-1] == 3:
        return tuple(shape[:2])
    if len(shape) == 3 and shape[0] == 3:
        return tuple(shape[1:])
    raise ValueError(f"Expected RGB video shape, got {shape}")


def intrinsics(archive, role: str, episodes: int, *, source_hw: tuple[int, int], cached: bool) -> np.ndarray:
    """Return [E,3,3] in the pixel coordinates of the returned RGB, including any padding."""
    scaled = f"K_224_{role}"
    key = scaled if cached and scaled in archive else f"K_{role}"
    matrix = np.asarray(archive[key], dtype=np.float32)
    if matrix.shape not in ((3, 3), (episodes, 3, 3)) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid {key} calibration, expected finite [3,3] or [{episodes},3,3]")
    if (matrix[..., (0, 1), (0, 1)] <= 0).any() or not np.allclose(matrix[..., 2, :], (0, 0, 1)):
        raise ValueError(f"Invalid OpenCV intrinsic matrix in {key}")
    if cached and key != scaled:
        matrix = transforms.resize_intrinsic(matrix, source_hw, (224, 224))
    return np.broadcast_to(matrix, (episodes, 3, 3))
