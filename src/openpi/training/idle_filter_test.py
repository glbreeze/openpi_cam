import dataclasses
import json
import logging
from types import SimpleNamespace

import datasets
import numpy as np
import pytest
import torch

from openpi.training import config
from openpi.training import data_loader
from openpi.training.idle_filter import IdleFilterConfig
from openpi.training.idle_filter import IdleFilteredDataset
from openpi.training.idle_filter import compute_active_indices
from openpi.training.idle_filter import summarize_idle_filter


def select(values, episodes=None, **kwargs):
    if episodes is None:
        episodes = np.zeros(len(values), dtype=int)
    return compute_active_indices(np.asarray(values), np.asarray(episodes), IdleFilterConfig(enabled=True, **kwargs))


def test_boundaries_and_summary():
    episodes = np.repeat([4, 9], [4, 3])
    kept = select([0, 1, 1, 1, 8, 9, 10], episodes, window_steps=30)
    np.testing.assert_array_equal(kept, [0, 4, 5])
    assert kept.dtype == np.int64
    assert summarize_idle_filter(episodes, kept) == pytest.approx(
        {
            "total_frames": 7,
            "kept_frames": 3,
            "skipped_frames": 4,
            "skipped_pct": 400 / 7,
            "episode_skipped_pct_min": 100 / 3,
            "episode_skipped_pct_mean": (75 + 100 / 3) / 2,
            "episode_skipped_pct_max": 75,
        }
    )


def test_pause_and_resumption():
    actions = [1] + [0] * 8 + [1, 2, 2]
    np.testing.assert_array_equal(select(actions, window_steps=3), [0, 6, 7, 8, 9])
    np.testing.assert_array_equal(select(actions, window_steps=3, keep_idle_stride=3), [0, 1, 4, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(select(actions, window_steps=3, keep_terminal_steps=2), [0, 6, 7, 8, 9, 10, 11])


def test_motion_across_processing_blocks():
    values = np.zeros((10000, 2))
    values[4100:, 0] = 2
    values[8195:, 1] = 8
    episodes = np.arange(len(values)) >= 8195
    np.testing.assert_array_equal(select(values, episodes, window_steps=30), np.r_[4070:4100, 8195])


def test_openarm_thresholds_and_state():
    thresholds = ((0.5,) * 7 + (1.0,)) * 2
    actions = np.zeros((5, 16))
    actions[1:, 7] = 0.75
    actions[2:, 8] = -0.5
    actions[3:, 15] = 1
    np.testing.assert_array_equal(select(actions, window_steps=1, action_threshold=thresholds), [1, 2])
    np.testing.assert_array_equal(select(actions, window_steps=1, action_threshold=0.5), [0, 1, 2])
    cfg = IdleFilterConfig(enabled=True, window_steps=1, action_threshold=thresholds, state_fallback=True)
    states = np.zeros_like(actions)
    states[4, 0] = 0.5
    np.testing.assert_array_equal(compute_active_indices(actions, np.zeros(5), cfg, states=states), [1, 2, 3])
    with pytest.raises(ValueError, match=r"observation.state"):
        compute_active_indices(actions, np.zeros(5), cfg)


def test_still_episodes_and_empty():
    episodes = [0] * 4 + [1] * 5 + [2]
    np.testing.assert_array_equal(select(np.zeros(10), episodes), [0, 4, 9])
    np.testing.assert_array_equal(select(np.zeros(10), episodes, keep_idle_stride=3), [0, 3, 4, 7, 9])
    np.testing.assert_array_equal(select(np.zeros(10), episodes, keep_terminal_steps=2), [2, 3, 7, 8, 9])
    assert select([]).size == 0
    assert summarize_idle_filter(np.array([]), select([]))["skipped_pct"] == 0
    np.testing.assert_array_equal(compute_active_indices(np.zeros(10), episodes, IdleFilterConfig()), np.arange(10))


@pytest.mark.parametrize("window", [1, 2, 6, 15, 30, 500])
def test_matches_literal_definition(window):
    rng = np.random.default_rng(723)
    episodes = np.repeat(np.arange(25), rng.integers(1, 85, size=25))
    actions = rng.normal(size=(len(episodes), 3)).cumsum(axis=0)
    expected = []
    for ep in np.unique(episodes):
        rows = np.flatnonzero(episodes == ep)
        expected.extend(
            [i for i in rows if np.any(np.abs(actions[i + 1 : min(i + window, rows[-1]) + 1] - actions[i]) >= 4)]
            or [rows[0]]
        )
    np.testing.assert_array_equal(select(actions, episodes, window_steps=window, action_threshold=4), expected)


def test_precomputed(tmp_path):
    path = tmp_path / "active_indices.json"
    cfg = IdleFilterConfig(enabled=True, precomputed_indices_path=str(path))
    episodes = np.array([1, 1, 1, 2, 2])
    for payload in [[2, 1, 2], {"total_frames": 5, "active_indices": [1, 2]}]:
        path.write_text(json.dumps(payload))
        np.testing.assert_array_equal(compute_active_indices(None, episodes, cfg), [1, 2, 3])
    for payload in [[5], [-1], [True], [1.2], {"total_frames": 6, "active_indices": [0]}]:
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=r"active_indices|total_frames"):
            compute_active_indices(None, episodes, cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_steps": 0},
        {"keep_idle_stride": -1},
        {"keep_terminal_steps": -1},
        {"action_threshold": (1, 2)},
        {"action_threshold": float("nan")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError, match=r"window_steps|action_threshold"):
        select([1, 2], **kwargs)


def test_wrapper(caplog):
    with caplog.at_level(logging.INFO):
        wrapped = IdleFilteredDataset(list("abcde"), np.array([1, 4]))
    assert len(wrapped) == 2
    assert wrapped[0] == "b"
    assert wrapped[-1] == "e"
    assert "IdleFilteredDataset: kept 2 / 5 frames (skipped 3, 60.00%)" in caplog.text


def test_create_torch_dataset(monkeypatch, tmp_path):
    class MockLeRobot:
        def __init__(self, repo_id, delta_timestamps, **_kwargs):
            assert repo_id == "example"
            assert delta_timestamps == {"action": [0, 1 / 30, 2 / 30]}
            self.hf_dataset = datasets.Dataset.from_dict(
                {
                    "episode_index": [0] * 6,
                    "action": [[0], [0], [1], [1], [1], [2]],
                    "observation.state": [[0], [1], [1], [1], [1], [1]],
                    "image": ["unused"] * 6,
                },
                features=datasets.Features(
                    {
                        "episode_index": datasets.Value("int64"),
                        "action": datasets.Sequence(datasets.Value("float32"), length=1),
                        "observation.state": datasets.Sequence(datasets.Value("float32")),
                        "image": datasets.Value("string"),
                    }
                ),
            )
            self.hf_dataset.set_transform(lambda _: pytest.fail("HF transform invoked"))
            self.calls = []

        def __len__(self):
            return 6

        def __getitem__(self, i):
            self.calls.append(i)
            return [min(t, len(self) - 1) for t in range(i, i + 3)]

    meta = SimpleNamespace(fps=30)
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda *_a, **_kw: meta)
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDataset", MockLeRobot)
    data = config.DataConfig(repo_id="example", action_sequence_keys=("action",))
    original = data_loader.create_torch_dataset(data, 3, None)
    assert isinstance(original, MockLeRobot)
    assert len(original) == 6
    cfg = IdleFilterConfig(enabled=True, window_steps=1)
    filtered = data_loader.create_torch_dataset(dataclasses.replace(data, idle_filter=cfg), 3, None)
    assert filtered.base_dataset.calls == []
    assert len(filtered) == 2
    assert filtered[0] == [1, 2, 3]
    assert filtered[1] == [4, 5, 5]
    cfg = dataclasses.replace(cfg, state_fallback=True)
    combined = data_loader.create_torch_dataset(dataclasses.replace(data, idle_filter=cfg), 3, None)
    np.testing.assert_array_equal(combined.indices, [0, 1, 4])
    path = tmp_path / "active_indices.json"
    path.write_text("[3]")
    cfg = dataclasses.replace(cfg, precomputed_indices_path=str(path))
    precomputed = data_loader.create_torch_dataset(dataclasses.replace(data, idle_filter=cfg), 3, None)
    assert precomputed[0] == [3, 4, 5]


def test_lerobot_terminal_padding(monkeypatch):
    """Use real LeRobot query logic with two in-memory episodes and a padded action horizon."""

    meta = SimpleNamespace(fps=30, video_keys=[], tasks={0: "hold"})

    def init(self, repo_id, delta_timestamps, **_kwargs):
        self.meta = meta
        self.image_transforms = None
        self.delta_indices = {"action": [round(t * meta.fps) for t in delta_timestamps["action"]]}
        self.episode_data_index = {"from": torch.tensor([0, 3]), "to": torch.tensor([3, 6])}
        self.hf_dataset = datasets.Dataset.from_dict(
            {"episode_index": [0, 0, 0, 1, 1, 1], "task_index": [0] * 6, "action": [[1], [1], [2], [8], [8], [9]]}
        ).with_format("torch")

    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda *_a, **_kw: meta)
    monkeypatch.setattr(data_loader.lerobot_dataset.LeRobotDataset, "__init__", init)
    cfg = config.DataConfig(
        repo_id="example",
        action_sequence_keys=("action",),
        idle_filter=IdleFilterConfig(enabled=True, window_steps=1, keep_terminal_steps=1),
    )
    filtered = data_loader.create_torch_dataset(cfg, 3, None)
    np.testing.assert_array_equal(filtered.indices, [1, 2, 4, 5])
    np.testing.assert_array_equal(filtered[0]["action"], [[1], [2], [2]])
    np.testing.assert_array_equal(filtered[1]["action"], [[2], [2], [2]])
    np.testing.assert_array_equal(filtered[2]["action"], [[8], [9], [9]])
    np.testing.assert_array_equal(filtered[2]["action_is_pad"], [False, False, True])
