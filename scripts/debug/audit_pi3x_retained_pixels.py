#!/usr/bin/env python3
"""Audit Pi3X confidence-gate retained-pixel ratios from existing caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_dataset(value: str) -> tuple[str, Path]:
    label, separator, root = value.partition("=")
    if not separator or not label or not root:
        raise argparse.ArgumentTypeError("datasets must use LABEL=/absolute/cache/path")
    return label, Path(root)


def audit_cache(root: Path, thresholds: list[float]) -> dict[str, object]:
    if not root.is_dir():
        raise FileNotFoundError(root)

    camera_results: dict[str, object] = {}
    total_pixels = 0
    total_retained = np.zeros(len(thresholds), dtype=np.int64)
    total_frames = 0
    total_files = 0

    for camera_dir in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        camera_pixels = 0
        camera_retained = np.zeros(len(thresholds), dtype=np.int64)
        camera_frames = 0
        files = sorted(camera_dir.glob("episode_*.npz"))
        for path in files:
            with np.load(path) as data:
                confidence = 1.0 / (1.0 + np.exp(-np.asarray(data["conf"], dtype=np.float32)))
            camera_pixels += confidence.size
            camera_frames += int(confidence.shape[0])
            for index, threshold in enumerate(thresholds):
                camera_retained[index] += np.count_nonzero(confidence > threshold)

        ratios = {
            f"{threshold:g}": float(count / camera_pixels) if camera_pixels else None
            for threshold, count in zip(thresholds, camera_retained, strict=True)
        }
        camera_results[camera_dir.name] = {
            "files": len(files),
            "frames": camera_frames,
            "pixels": camera_pixels,
            "retained_ratio": ratios,
        }
        total_pixels += camera_pixels
        total_retained += camera_retained
        total_frames += camera_frames
        total_files += len(files)

    return {
        "root": str(root),
        "files": total_files,
        "view_frames": total_frames,
        "pixels": total_pixels,
        "retained_ratio": {
            f"{threshold:g}": float(count / total_pixels) if total_pixels else None
            for threshold, count in zip(thresholds, total_retained, strict=True)
        },
        "cameras": camera_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", type=parse_dataset, required=True)
    parser.add_argument("--threshold", action="append", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    thresholds = sorted(set(args.threshold))
    if not thresholds or thresholds[0] < 0.0 or thresholds[-1] > 1.0:
        raise ValueError("thresholds must lie in [0, 1]")

    result = {
        "gate": "sigmoid(cached confidence logit) > tau",
        "thresholds": thresholds,
        "datasets": {label: audit_cache(root, thresholds) for label, root in args.dataset},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
