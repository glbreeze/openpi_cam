import dataclasses
import functools
import hashlib
import logging
import math
import os
import pathlib
import struct
import zipfile

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

logger = logging.getLogger("openpi.libero_policy")


def make_libero_example() -> dict:
    """Creates a random input example for the Libero policy."""
    return {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _adjust_K_for_openpi_image_flip(K) -> np.ndarray:  # noqa: N802
    """Absorb openpi's `_preprocess_image` `[::-1, ::-1]` flip into K.

    openpi flips the LIBERO image on both axes before feeding it to the model:
      - `flipud` maps opengl-y-up onto standard y-down pixel convention; this
        is already consistent with positive fy, so cy/fy stay unchanged.
      - `fliplr` mirrors x; with a centered principal point (cx = W/2) the
        correct absorption is `fx -> -fx`, which flips ray directions in x
        and inverts the u-coordinate of the projection.

    Must be paired with `_mujoco_to_opencv_extrinsic` on the matching camera
    extrinsic so that `K @ viewmat @ X_w` projects into the flipped image
    consistently.

    Inputs may be float ndarray or torch tensor. Returns the same type.
    """
    K_out = np.asarray(K).copy()
    K_out[..., 0, 0] = -K_out[..., 0, 0]
    return K_out.astype(np.float32)


def _mujoco_to_opencv_extrinsic(T) -> np.ndarray:
    """Convert a (4, 4) camera-to-world extrinsic from MuJoCo to OpenCV camera-frame convention.

    MuJoCo's ``cam_xmat`` stores the camera axes in world coords as (x-right,
    y-up, z-back) — the OpenGL convention. Our intrinsic K (positive fx/fy,
    cx=W/2, cy=H/2, plus the `fx -> -fx` fliplr adjustment) is a standard
    OpenCV pinhole matrix that assumes an (x-right, y-down, z-forward) camera
    frame. To pair them cleanly we redefine the camera frame by
    right-multiplying the C2W matrix by diag(1, -1, -1, 1) — this negates the
    camera's y and z axes without moving the camera in the world:

        T_wc_opencv = T_wc_mujoco @ diag(1, -1, -1, 1)

    Concretely this negates columns 1 and 2 of the rotation block while
    leaving the translation column and the homogeneous row untouched. The
    result is a valid SE(3) matrix whose viewmat maps world points into the
    OpenCV camera frame used by `K` and by `ray_embed`.

    Applying this on every extrinsic that is paired with an image that has
    been fed through openpi's `_preprocess_image` (`[::-1, ::-1]`) is what
    makes `K @ viewmat @ X_w` land on the correct pixel in the stored (flipped)
    image.
    """
    T_out = np.asarray(T).copy()
    T_out[..., :3, 1] = -T_out[..., :3, 1]
    T_out[..., :3, 2] = -T_out[..., :3, 2]
    return T_out.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class LiberoInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        # Pi0 models support three image inputs at the moment: one third-person view,
        # and two wrist views (left and right). If your dataset does not have a particular type
        # of image, e.g. wrist images, you can comment it out here and replace it with zeros like we do for the
        # right wrist image below.
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        # ---- processing possible camera param ----
        if "observation/agent_extrinsic" in data:
            inputs["agent_extrinsic"] = _mujoco_to_opencv_extrinsic(data["observation/agent_extrinsic"])

        if "observation/wrist_extrinsic" in data:
            inputs["wrist_extrinsic"] = _mujoco_to_opencv_extrinsic(data["observation/wrist_extrinsic"])

        if "observation/agent_intrinsic" in data:
            inputs["agent_intrinsic"] = _adjust_K_for_openpi_image_flip(data["observation/agent_intrinsic"])

        if "observation/wrist_intrinsic" in data:
            inputs["wrist_intrinsic"] = _adjust_K_for_openpi_image_flip(data["observation/wrist_intrinsic"])

        # ---- Geometry distillation targets, when cached upstream by target loaders ----
        for key in (
            "pi3x_target_xy",
            "pi3x_target_logz",
            "pi3x_target_conf",
            "point_target_xy",
            "point_target_logz",
            "point_target_conf",
            "point_target_source",
        ):
            if key in data:
                inputs[key] = data[key]

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


def _spatial_flip_views(arrays: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    """Apply a per-view 180-degree spatial flip to (V, H, W, C) arrays.

    Used to compensate for legacy Pi3X caches generated before the
    `cache_pi3x_targets._prep_images` orientation fix: the cached arrays were
    aligned to the un-rotated MuJoCo image, so they need flipping to match the
    parquet-orientation image the model trains on.
    """
    return tuple(np.ascontiguousarray(a[:, ::-1, ::-1, :]) for a in arrays)


@dataclasses.dataclass(frozen=True)
class Pi3xLiberoTargetLoader(transforms.DataTransformFn):
    """Inject pre-computed Pi3X patch-level distillation targets into the data dict.

    Reads `episode_index` / `frame_index` from the LeRobot row, looks up
    `{root}/{cam}/episode_{NNNNNN}.npz` for each cam in `cam_to_npz_subdir`, slices
    the row at `frame_index`, and stacks across cams to produce the V views consumed
    by the auxiliary point head loss.

    The cam list ordering must match the openpi image insertion order
    (`base_0_rgb`, `left_wrist_0_rgb`, ...). Padded views (e.g. LIBERO's
    `right_wrist_0_rgb`) have no teacher target and are excluded — the loss site
    slices `pred[:, :V]` to match.

    `pi3x_legacy_flip=True` applies a 180-degree spatial flip to the loaded
    arrays. Set this when consuming a Pi3X cache produced before the
    `cache_pi3x_targets._prep_images` orientation fix; new caches do not need it.
    """

    root: str
    cam_to_npz_subdir: tuple[tuple[str, str], ...] = (
        ("base", "agent"),
        ("left_wrist", "wrist"),
    )
    pi3x_legacy_flip: bool = False

    def __call__(self, data: dict) -> dict:
        episode_index = int(np.asarray(data["episode_index"]).item())
        frame_index = int(np.asarray(data["frame_index"]).item())

        xy, logz, conf = _load_point_target_views(
            self.root,
            episode_index,
            frame_index,
            self.cam_to_npz_subdir,
        )
        if self.pi3x_legacy_flip:
            xy, logz, conf = _spatial_flip_views((xy, logz, conf))

        data["pi3x_target_xy"] = xy
        data["pi3x_target_logz"] = logz
        data["pi3x_target_conf"] = conf
        return data


_POINT_KEYS = ("xy", "log_z", "conf")


@functools.lru_cache(maxsize=2048)
def _point_layout(path: pathlib.Path, _inode: int, _size: int, _mtime_ns: int):
    """Cache only offsets and array descriptors. Reparse replaced episode files."""
    layout = []
    with path.open("rb", buffering=0) as stream, zipfile.ZipFile(stream) as archive:
        for key in _POINT_KEYS:
            info = archive.getinfo(f"{key}.npy")
            if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
                return None
            # np.savez can write a ZIP64 extra field only in the local header.
            stream.seek(info.header_offset)
            signature, flags, method, name_len, extra_len = struct.unpack("<4s2xHH16xHH", stream.read(30))
            if signature != b"PK\x03\x04" or flags != info.flag_bits or method != info.compress_type:
                return None
            if stream.read(name_len) != info.filename.encode("ascii"):
                return None
            start = stream.seek(extra_len, 1)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                return None
            if fortran or not shape or dtype.hasobject or not dtype.itemsize or min(shape) < 0:
                return None
            offset = stream.tell()
            if offset + math.prod(shape) * dtype.itemsize != start + info.file_size:
                return None
            layout.append((offset, shape, dtype, fortran))
    return tuple(layout)


def _read_exact(stream, nbytes: int) -> bytes:
    """Read exactly nbytes from a raw stream, tolerating short POSIX/NFS reads."""
    chunk = stream.read(nbytes)
    if len(chunk) == nbytes:
        return chunk
    parts = [chunk]
    remaining = nbytes - len(chunk)
    while remaining > 0:
        more = stream.read(remaining)
        if not more:
            raise EOFError(f"Short read in point target ({nbytes - remaining}/{nbytes} bytes)")
        parts.append(more)
        remaining -= len(more)
    return b"".join(parts)


def _read_point_frame(path: pathlib.Path, frame_index: int) -> tuple[np.ndarray, ...]:
    # mmap_mode does not apply to NPZ members. Use unbuffered reads to avoid
    # pulling adjacent frames into each worker for these random accesses.
    try:
        with path.open("rb", buffering=0) as stream:
            stat = os.fstat(stream.fileno())
            layout = _point_layout(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if layout is not None:
                result = []
                for offset, shape, dtype, _ in layout:
                    index = frame_index if frame_index >= 0 else frame_index + shape[0]
                    if not 0 <= index < shape[0]:
                        raise IndexError(f"index {frame_index} is out of bounds for axis 0 with size {shape[0]}")
                    row_bytes = math.prod(shape[1:]) * dtype.itemsize
                    stream.seek(offset + index * row_bytes)
                    data = _read_exact(stream, row_bytes)
                    result.append(np.frombuffer(data, dtype=dtype).reshape(shape[1:]).astype(np.float32, copy=False))
                return tuple(result)
    except IndexError:
        raise
    except Exception:
        logger.debug("Cannot read point targets directly from %s, retrying with NumPy", path, exc_info=True)

    with np.load(path) as archive:
        return tuple(np.array(archive[key][frame_index], dtype=np.float32, copy=True) for key in _POINT_KEYS)


def _load_point_target_views(
    root: str,
    episode_index: int,
    frame_index: int,
    cam_to_npz_subdir: tuple[tuple[str, str], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one frame of stacked point targets from a Pi3X- or GT-style cache."""
    root_path = pathlib.Path(root).expanduser()
    xy_views, logz_views, conf_views = [], [], []
    for _, subdir in cam_to_npz_subdir:
        npz_path = root_path / subdir / f"episode_{episode_index:06d}.npz"
        xy, logz, conf = _read_point_frame(npz_path, frame_index)
        xy_views.append(xy)
        logz_views.append(logz)
        conf_views.append(conf)

    return (
        np.stack(xy_views, axis=0),  # (V, H, W, 2)
        np.stack(logz_views, axis=0),  # (V, H, W, 1)
        np.stack(conf_views, axis=0),  # (V, H, W, 1)
    )


@dataclasses.dataclass(frozen=True)
class MixedPointTargetLoader(transforms.DataTransformFn):
    """Inject a deterministic per-sample mix of simulator-GT and Pi3X point targets.

    `gt_ratio=0.5` means each (episode_index, frame_index) independently selects
    GT with 50% probability and Pi3X otherwise. The hash-based selection is stable
    across dataloader workers, DDP ranks, and resumed runs.
    """

    pi3x_root: str
    gt_root: str
    gt_ratio: float = 0.5
    seed: int = 0
    cam_to_npz_subdir: tuple[tuple[str, str], ...] = (
        ("base", "agent"),
        ("left_wrist", "wrist"),
    )
    pi3x_legacy_flip: bool = False

    def __post_init__(self):
        if not 0.0 <= self.gt_ratio <= 1.0:
            raise ValueError(f"gt_ratio must be in [0, 1], got {self.gt_ratio}")

    def _use_gt(self, episode_index: int, frame_index: int) -> bool:
        key = f"{self.seed}:{episode_index}:{frame_index}".encode()
        value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
        return (value / float(1 << 64)) < self.gt_ratio

    def __call__(self, data: dict) -> dict:
        episode_index = int(np.asarray(data["episode_index"]).item())
        frame_index = int(np.asarray(data["frame_index"]).item())
        source = 1 if self._use_gt(episode_index, frame_index) else 0
        root = self.gt_root if source else self.pi3x_root

        xy, logz, conf = _load_point_target_views(
            root,
            episode_index,
            frame_index,
            self.cam_to_npz_subdir,
        )
        # Only Pi3X-loaded views need the legacy flip; GT-loaded views are
        # already in parquet-orientation.
        if self.pi3x_legacy_flip and source == 0:
            xy, logz, conf = _spatial_flip_views((xy, logz, conf))
        data["point_target_xy"] = xy
        data["point_target_logz"] = logz
        data["point_target_conf"] = conf
        # 1 == simulator GT, 0 == Pi3X. Kept as float for simple batching/logging.
        data["point_target_source"] = np.asarray(source, dtype=np.float32)
        return data


@dataclasses.dataclass(frozen=True)
class DualPointTargetLoader(transforms.DataTransformFn):
    """Inject separate simulator-GT and Pi3X targets for weighted dual-loss training.

    `pi3x_disabled_cams` lists model-side cam keys (the left entry of each
    `cam_to_npz_subdir` tuple) for which the Pi3X teacher should be silenced —
    typically because Pi3X is OOD on that view (e.g., RoboTwin's right_wrist
    where the gripper occupies the frame). For each listed cam, the Pi3X slot
    in the (V, H, W, C) tensors is overwritten with the GT slot, so the
    downstream dual-loss `alpha*L(pred,GT) + (1-alpha)*L(pred,Pi3X)` reduces to
    `L(pred,GT)` for that view (both terms become the GT loss). Shapes stay
    consistent so no loss-site changes are needed.
    """

    pi3x_root: str
    gt_root: str
    gt_weight: float = 0.5
    cam_to_npz_subdir: tuple[tuple[str, str], ...] = (
        ("base", "agent"),
        ("left_wrist", "wrist"),
    )
    pi3x_legacy_flip: bool = False
    pi3x_disabled_cams: tuple[str, ...] = ()

    def __post_init__(self):
        if not 0.0 <= self.gt_weight <= 1.0:
            raise ValueError(f"gt_weight must be in [0, 1], got {self.gt_weight}")
        cam_keys = {cam for cam, _ in self.cam_to_npz_subdir}
        unknown = set(self.pi3x_disabled_cams) - cam_keys
        if unknown:
            raise ValueError(
                f"pi3x_disabled_cams contains keys not in cam_to_npz_subdir: {sorted(unknown)}"
            )

    def __call__(self, data: dict) -> dict:
        episode_index = int(np.asarray(data["episode_index"]).item())
        frame_index = int(np.asarray(data["frame_index"]).item())

        xy_pi3x, logz_pi3x, conf_pi3x = _load_point_target_views(
            self.pi3x_root,
            episode_index,
            frame_index,
            self.cam_to_npz_subdir,
        )
        if self.pi3x_legacy_flip:
            xy_pi3x, logz_pi3x, conf_pi3x = _spatial_flip_views((xy_pi3x, logz_pi3x, conf_pi3x))
        xy_gt, logz_gt, conf_gt = _load_point_target_views(
            self.gt_root,
            episode_index,
            frame_index,
            self.cam_to_npz_subdir,
        )

        if self.pi3x_disabled_cams:
            disabled_idx = [
                i for i, (cam, _) in enumerate(self.cam_to_npz_subdir) if cam in self.pi3x_disabled_cams
            ]
            for i in disabled_idx:
                xy_pi3x[i] = xy_gt[i]
                logz_pi3x[i] = logz_gt[i]
                conf_pi3x[i] = conf_gt[i]

        # Keep the two teachers separate. The model computes
        # alpha * L(pred, GT) + (1-alpha) * L(pred, Pi3X).
        data["point_target_xy"] = xy_gt
        data["point_target_logz"] = logz_gt
        data["point_target_conf"] = conf_gt
        data["pi3x_target_xy"] = xy_pi3x
        data["pi3x_target_logz"] = logz_pi3x
        data["pi3x_target_conf"] = conf_pi3x
        data["point_target_source"] = np.asarray(self.gt_weight, dtype=np.float32)
        return data


@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        # For Libero, we only return the first 7 actions (since the rest is padding).
        # For your own dataset, replace `7` with the action dimension of your dataset.
        return {"actions": np.asarray(data["actions"][:, :7])}
