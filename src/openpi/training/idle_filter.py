"""Select LeRobot sample starts without changing the timeline used for action chunks."""

import dataclasses
import json
import logging
from pathlib import Path
from typing import SupportsIndex

import numpy as np
from torch.utils.data import Dataset


@dataclasses.dataclass(frozen=True)
class IdleFilterConfig:
    """Excursions use raw dataset units. A stride retains the first idle start and every Nth thereafter."""

    enabled: bool = False
    window_steps: int = 15
    action_threshold: float | tuple[float, ...] = 0.01
    state_fallback: bool = False
    keep_idle_stride: int = 0
    keep_terminal_steps: int = 0
    precomputed_indices_path: str | None = None


def _episode_starts(episodes: np.ndarray) -> np.ndarray:
    if episodes.ndim != 1:
        raise ValueError("episode_indices must be one-dimensional")
    return np.flatnonzero(np.r_[True, episodes[1:] != episodes[:-1]]) if len(episodes) else np.empty(0, dtype=np.int64)


def _motion(values: np.ndarray, threshold: float | tuple[float, ...], window: int, ends: np.ndarray) -> np.ndarray:
    """Process bounded blocks with enough right overlap for a full lookahead."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1] or len(values) != len(ends) or not np.isfinite(values).all():
        raise ValueError("Expected finite [frames, dimensions] data aligned with episode_indices")
    limits = np.asarray(threshold, dtype=np.float64)
    if limits.shape not in ((), (values.shape[1],)) or not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("action_threshold must be positive and finite, scalar or one per dimension")

    active = np.empty(len(values), dtype=bool)
    block_size = max(4096, window)
    for start in range(0, len(values), block_size):
        stop = min(start + block_size, len(values))
        block = values[start : stop + window]
        last = np.minimum(ends[start : start + len(block)] - start, len(block) - 1)
        active[start:stop] = _block_motion(block, limits, window, last)[: stop - start]
    return active


def _block_motion(values: np.ndarray, limits: np.ndarray, window: int, ends: np.ndarray) -> np.ndarray:
    """Double the covered range by combining overlapping extrema clamped to each episode's last row."""
    # Including t in both extrema is equivalent for positive thresholds. Never construct an N x W x D array.
    rows = np.arange(len(values))
    lo, hi = values.copy(), values.copy()
    scratch = np.empty_like(lo)
    covered = 0
    while covered < window:
        offset = min(covered + 1, window - covered)
        future = np.minimum(rows + offset, ends)
        for extrema, combine in ((lo, np.minimum), (hi, np.maximum)):
            np.take(extrema, future, axis=0, out=scratch, mode="clip")
            combine(extrema, scratch, out=extrema)
        covered += offset
    np.subtract(values, lo, out=lo)
    hi -= values
    np.maximum(lo, hi, out=lo)
    return np.any(lo >= limits, axis=1)


def _load_indices(path: str, size: int) -> np.ndarray:
    data = json.loads(Path(path).expanduser().read_text())
    if isinstance(data, dict):
        if data.get("total_frames", size) != size:
            raise ValueError("Precomputed total_frames does not match the dataset")
        data = data.get("active_indices")
    if not isinstance(data, list) or any(type(i) is not int or not 0 <= i < size for i in data):
        raise ValueError("Expected a list of in-range integer active_indices")
    mask = np.zeros(size, dtype=bool)
    mask[data] = True
    return mask


def load_precomputed_indices(path: str, size: int) -> np.ndarray:
    """Load an exact global split, including any deliberately omitted episodes."""
    return np.flatnonzero(_load_indices(path, size)).astype(np.int64, copy=False)


def compute_active_indices(
    actions: np.ndarray | None,
    episode_indices: np.ndarray,
    cfg: IdleFilterConfig,
    *,
    states: np.ndarray | None = None,
) -> np.ndarray:
    """Return original row numbers. Explicit JSON indices override motion, stride and terminal settings.

    Episodes are contiguous runs. Keep the first row of any run that would otherwise be empty.
    With state_fallback, either action or observation.state motion is sufficient.
    """
    episodes = np.asarray(episode_indices)
    starts = _episode_starts(episodes)
    size = len(episodes)
    if not cfg.enabled:
        return np.arange(size, dtype=np.int64)
    if cfg.precomputed_indices_path is not None:
        keep = _load_indices(cfg.precomputed_indices_path, size)
    else:
        counts = (cfg.window_steps, cfg.keep_idle_stride, cfg.keep_terminal_steps)
        if not all(isinstance(x, int | np.integer) for x in counts) or cfg.window_steps < 1 or min(counts) < 0:
            raise ValueError("window_steps must be positive and retention counts nonnegative")
        lengths = np.diff(np.r_[starts, size])
        ends = np.repeat(starts + lengths - 1, lengths)
        window = min(cfg.window_steps, int(lengths.max(initial=1)) - 1)
        keep = _motion(actions, cfg.action_threshold, window, ends)
        if cfg.state_fallback:
            if states is None:
                raise ValueError("state_fallback requires observation.state")
            keep |= _motion(states, cfg.action_threshold, window, ends)
        rows = np.arange(size)
        if cfg.keep_idle_stride:
            # Reset at each episode start and immediately after each active row.
            reset = np.roll(keep, 1)
            reset[starts] = True
            run_start = np.maximum.accumulate(np.where(reset, rows, 0))
            keep |= (rows - run_start) % cfg.keep_idle_stride == 0
        if cfg.keep_terminal_steps:
            keep |= ends - rows < cfg.keep_terminal_steps

    has_start = np.logical_or.reduceat(keep, starts)
    keep[starts[~has_start]] = True
    return np.flatnonzero(keep).astype(np.int64, copy=False)


def summarize_idle_filter(episode_indices: np.ndarray, active_indices: np.ndarray) -> dict[str, int | float]:
    """Frame-weighted overall savings and unweighted per-episode percentages."""
    starts = _episode_starts(np.asarray(episode_indices))
    total = len(episode_indices)
    mask = np.zeros(total, dtype=bool)
    mask[active_indices] = True
    skipped = int((~mask).sum())
    rates = np.add.reduceat(~mask, starts) * 100 / np.diff(np.r_[starts, total])
    return {
        "total_frames": total,
        "kept_frames": total - skipped,
        "skipped_frames": skipped,
        "skipped_pct": 100 * skipped / max(total, 1),
        "episode_skipped_pct_min": float(rates.min()) if total else 0.0,
        "episode_skipped_pct_mean": float(rates.mean()) if total else 0.0,
        "episode_skipped_pct_max": float(rates.max()) if total else 0.0,
    }


class IdleFilteredDataset(Dataset):
    """Map sample starts only. LeRobot still resolves every delta timestamp on the unfiltered dataset."""

    def __init__(self, base_dataset, indices: np.ndarray):
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        total = len(base_dataset)
        skipped = total - len(self)
        logging.info(
            "IdleFilteredDataset: kept %d / %d frames (skipped %d, %.2f%%)",
            len(self),
            total,
            skipped,
            100 * skipped / max(total, 1),
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: SupportsIndex):
        return self.base_dataset[int(self.indices[index])]
