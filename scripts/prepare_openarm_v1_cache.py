"""Prepare global-row OpenArm v1 RGB and full-resolution Pi3X caches.

Run --rgb first or combine it with --pi3x. All roles share the unfiltered
LeRobot index. See docs/openarm_v1.md for calibration and training settings.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from openpi_client import image_tools
import torch

from openpi.shared import openarm_cache
from openpi.training.data_loader import LocalLeRobotV3Dataset

if __package__:
    from . import cache_pi3x_targets as teacher
else:
    import cache_pi3x_targets as teacher


def _rgb(dataset, role, directory, source_hw):
    key = f"observation.images.{role}"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / f"{role}.npy"
        frames = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(dataset), 224, 224, 3))
        count = 0
        for row, rgb in dataset.iter_video_frames(key):
            if rgb.shape[:2] != source_hw:
                raise ValueError(f"{role} row {row} has shape {rgb.shape}, expected {source_hw} RGB")
            frames[row] = image_tools.resize_with_pad(rgb, 224, 224)
            count += 1
        if count != len(dataset):
            raise ValueError(f"{role} decoded {count} rows, expected {len(dataset)}")
        frames.flush()
        del frames
        path.replace(directory / path.name)
    return count


def _load_teacher(args, device):
    repo = args.pi3x_repo.expanduser()
    if repo.is_dir():
        sys.path.insert(0, str(repo))
    # The Torch checkout and installed pi3 packages expose the same module.
    from pi3.models.pi3x import Pi3X

    checkpoint = Path(args.pi3x_ckpt).expanduser()
    if checkpoint.is_file():
        return teacher._build_pi3x(repo, str(checkpoint), device)  # noqa: SLF001
    return Pi3X.from_pretrained(str(checkpoint)).eval().to(device)


@torch.inference_mode()
def _targets(model, device, rgb, intrinsics, episode_indices, directory, batch_size):
    directory.mkdir(parents=True, exist_ok=True)
    dtype = (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    )
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        outputs = {
            name: np.lib.format.open_memmap(
                Path(tmp) / f"{name}.npy", mode="w+", dtype=np.float16, shape=(len(rgb), 224, 224, channels)
            )
            for name, channels in (("xy", 2), ("log_z", 1), ("conf", 1))
        }
        for start in range(0, len(rgb), batch_size):
            rows = slice(start, start + batch_size)
            images = teacher._prep_images(rgb[rows].copy(), 224).to(device)  # noqa: SLF001
            matrices = torch.from_numpy(intrinsics[episode_indices[rows]]).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                xy, log_z, conf = teacher.teacher_patch_forward(
                    model, images, matrices, output_resolution=224, log_z_mode="raw"
                )
            conf[:, :28] = -20.0
            conf[:, -28:] = -20.0
            for name, tensor in zip(outputs, (xy, log_z, conf), strict=True):
                values = tensor.half().cpu().numpy()
                if values.shape != outputs[name][rows].shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid Pi3X {name} at {directory}, batch starting at {start}")
                outputs[name][rows] = values
        for name, array in outputs.items():
            array.flush()
            (Path(tmp) / f"{name}.npy").replace(directory / f"{name}.npy")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--roles", nargs="+", default=["agent", "agent_3", "agent_5", "wrist_right"])
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--pi3x", action="store_true")
    parser.add_argument("--pi3x-ckpt", default="yyfz233/Pi3X", help="Local checkpoint file, HF directory or repo ID")
    parser.add_argument(
        "--pi3x-repo", type=Path, default=os.getenv("PI3X_REPO", "/scratch/yp2841/geometry-vla/Pi3X_Libero")
    )
    parser.add_argument("--calibration-path", type=Path, default=os.getenv("OPENARM_CALIBRATION_PATH"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if not (args.rgb or args.pi3x) or args.batch_size < 1:
        parser.error("Select --rgb and/or --pi3x and a positive batch size")
    root = args.dataset_root.expanduser()
    keys = tuple(f"observation.images.{role}" for role in args.roles)
    dataset = LocalLeRobotV3Dataset(root, action_horizon=1, selected_video_keys=keys)
    features = json.loads((root / "meta/info.json").read_text())["features"]
    sizes = {role: openarm_cache.video_hw(features[key]) for role, key in zip(args.roles, keys, strict=True)}
    directory = args.out_dir.expanduser()
    rgb_dir = directory / "rgb_224"
    manifest = {"dataset_root": str(root.resolve()), "total_frames": len(dataset), "roles": {}}
    if args.rgb:
        rgb_dir.mkdir(parents=True, exist_ok=True)
        for role, hw in sizes.items():
            print(f"Decoding {role} ({len(dataset)} frames)", flush=True)
            manifest["roles"][role] = _rgb(dataset, role, rgb_dir, hw)
        (rgb_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.pi3x:
        device = torch.device(args.device)
        rgb = openarm_cache.FrameCache(rgb_dir)
        calibration = args.calibration_path or root / "meta/calibration.npz"
        episodes = int(dataset.episode_indices[-1]) + 1
        with np.load(calibration.expanduser(), allow_pickle=False) as archive:
            matrices = {
                role: openarm_cache.intrinsics(archive, role, episodes, source_hw=hw, cached=True)
                for role, hw in sizes.items()
            }
        model = _load_teacher(args, device)
        target_dir = directory / "pi3x_224"
        for role in sizes:
            print(f"Running Pi3X for {role} ({len(dataset)} frames)", flush=True)
            frames = rgb.open(role, 3, np.uint8, length=len(dataset))
            _targets(model, device, frames, matrices[role], dataset.episode_indices, target_dir / role, args.batch_size)
            manifest["roles"][role] = len(frames)
        manifest["checkpoint"] = args.pi3x_ckpt
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
